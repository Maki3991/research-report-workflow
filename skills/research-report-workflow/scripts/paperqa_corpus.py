"""Check the manual-source gate, then build or query a project's PaperQA index."""

import argparse
import asyncio
from contextlib import AsyncExitStack, asynccontextmanager
import csv
import hashlib
from importlib.metadata import version
import json
import logging
import os
from pathlib import Path
import re
import sys
from tempfile import TemporaryDirectory


COLUMNS = {"source_id", "status", "title", "citation", "url", "file", "why", "action"}
STATUSES = {"ready", "manual", "web", "excluded"}
SUPPORTED = {".pdf", ".html", ".txt", ".md", ".docx", ".xlsx", ".pptx"}
CHUNK_CHARS = 3500
OVERLAP = 250
DIMENSIONS = 2048
SILICONFLOW_MODEL = "BAAI/bge-m3"
SILICONFLOW_URL = "https://api.siliconflow.cn/v1"
SILICONFLOW_DIMENSIONS = 1024
SILICONFLOW_BATCH_SIZE = 16


def source_path(root, entry):
    relative = Path(entry["file"].replace("\\", "/"))
    if relative.is_absolute() or relative.drive or ".." in relative.parts:
        raise ValueError(f"{entry['source_id']}: use a path relative to sources/.")
    path = (root / relative).resolve()
    if not path.is_relative_to(root) or path == root:
        raise ValueError(f"{entry['source_id']}: the source path must stay inside sources/.")
    return path


def read_catalog(project):
    root = (project / "sources").resolve()
    with (project / "sources.csv").open(encoding="utf-8-sig", newline="") as stream:
        reader = csv.DictReader(stream)
        if missing := COLUMNS - set(reader.fieldnames or ()):
            raise ValueError(f"Missing manifest columns: {', '.join(sorted(missing))}")
        entries = list(reader)
    ids, paths = set(), set()
    for entry in entries:
        if None in entry or any(entry[key] is None for key in COLUMNS):
            raise ValueError("Malformed sources.csv row. Quote fields that contain commas.")
        sid = entry["source_id"]
        if not re.fullmatch(r"[a-z0-9][a-z0-9-]*", sid) or sid in ids:
            raise ValueError(f"Invalid or duplicate source ID: {sid!r}")
        ids.add(sid)
        if entry["status"] not in STATUSES or not entry["title"].strip():
            raise ValueError(f"{sid}: supply a title and one of {', '.join(sorted(STATUSES))}.")
        if entry["status"] == "web" and not entry["url"]:
            raise ValueError(f"{sid}: an online source needs a URL.")
        if entry["status"] == "manual":
            if not all(entry[key].strip() for key in ("url", "file", "why", "action")):
                raise ValueError(f"{sid}: a manual source needs url, file, why and action.")
        if entry["status"] in {"ready", "manual"}:
            path = source_path(root, entry)
            if path in paths:
                raise ValueError(f"{sid}: another source uses the same local path.")
            paths.add(path)
        if entry["status"] == "ready":
            if not entry["citation"].strip() or path.suffix not in SUPPORTED:
                raise ValueError(f"{sid}: a ready source needs an explicit citation and a supported file type.")
    return root, entries


def inspection(root, entries):
    pending = [
        {
            "source_id": e["source_id"], "title": e["title"], "url": e["url"],
            "save_to": str(source_path(root, e)), "why": e["why"], "action": e["action"],
            "file_present": source_path(root, e).is_file(),
        }
        for e in entries if e["status"] == "manual"
    ]
    invalid = []
    for e in entries:
        if e["status"] == "ready":
            path = source_path(root, e)
            if not path.is_file() or path.stat().st_size == 0:
                invalid.append({"source_id": e["source_id"], "file": str(path)})
    return pending, invalid


def fingerprint(entries, locations, embedding_mode):
    hash_ = hashlib.sha256(
        f"manifest-v1/{version('paper-qa')}/{CHUNK_CHARS}/{OVERLAP}/{DIMENSIONS}".encode()
    )
    if embedding_mode == "siliconflow":
        hash_.update(f"/{SILICONFLOW_URL}/{SILICONFLOW_MODEL}/{SILICONFLOW_DIMENSIONS}".encode())
    for source_id, entry in sorted(entries.items()):
        identity = [source_id, entry["file"], entry["title"], entry["citation"]]
        hash_.update(json.dumps(identity, ensure_ascii=False).encode("utf-8"))
        with locations[source_id].open("rb") as file:
            hash_.update(hashlib.file_digest(file, "sha256").digest())
    return "corpus-" + hash_.hexdigest()[:16]


@asynccontextmanager
async def corpus_settings(embedding_mode, command, inherited_api_key):
    from paperqa import Settings

    if embedding_mode == "sparse" or command == "status":
        yield Settings
        return

    from dotenv import dotenv_values
    from lmi import EmbeddingModel
    from openai import APIConnectionError, APIStatusError, AsyncOpenAI

    env_file = Path.home() / ".codex" / ".env"
    api_key = (
        inherited_api_key
        or dotenv_values(env_file, interpolate=False).get("SILICONFLOW_API_KEY")
        or ""
    ).strip()
    if not api_key:
        raise ValueError(f"Set SILICONFLOW_API_KEY once in {env_file}.")

    async with AsyncOpenAI(api_key=api_key, base_url=SILICONFLOW_URL, timeout=30) as client:
        class SiliconFlowEmbedding(EmbeddingModel):
            name: str = SILICONFLOW_MODEL
            ndim: int = SILICONFLOW_DIMENSIONS

            async def embed_documents(self, texts: list[str]) -> list[list[float]]:
                vectors = []
                for offset in range(0, len(texts), SILICONFLOW_BATCH_SIZE):
                    batch = texts[offset : offset + SILICONFLOW_BATCH_SIZE]
                    try:
                        response = await client.embeddings.create(model=self.name, input=batch)
                    except APIConnectionError:
                        raise ValueError("Cannot connect to the SiliconFlow embedding API.") from None
                    except APIStatusError as exc:
                        raise ValueError(
                            f"SiliconFlow embedding API returned HTTP {exc.status_code}."
                        ) from None
                    rows = sorted(response.data, key=lambda row: row.index)
                    if [row.index for row in rows] != list(range(len(batch))) or any(
                        len(row.embedding) != self.ndim for row in rows
                    ):
                        raise ValueError("SiliconFlow returned unexpected embedding dimensions or row indices.")
                    vectors.extend(row.embedding for row in rows)
                return vectors

        class SiliconFlowSettings(Settings):
            def get_embedding_model(self) -> EmbeddingModel:
                return SiliconFlowEmbedding()

        if command == "build":
            await SiliconFlowEmbedding().embed_document("embedding connection test")
        yield SiliconFlowSettings


async def paperqa_command(args, project, root, entries):
    # LiteLLM may load a different .env while PaperQA imports.
    inherited_api_key = os.environ.get("SILICONFLOW_API_KEY")
    from anyio import Path as AsyncPath
    from paperqa import Docs
    from paperqa.agents.search import get_directory_index, maybe_get_manifest

    locations = {sid: source_path(root, entry) for sid, entry in entries.items()}
    relative = {sid: str(path.relative_to(root)) for sid, path in locations.items()}
    selected_paths = set(locations.values())
    index_root = project / ".paperqa"
    name = fingerprint(entries, locations, args.embedding)
    building = args.command == "build"
    if not building and not (index_root / name / "files.zip").is_file():
        raise ValueError("The current corpus has no saved index. Run build first.")

    async with AsyncExitStack() as stack:
        settings_type = await stack.enter_async_context(
            corpus_settings(args.embedding, args.command, inherited_api_key)
        )
        scratch = stack.enter_context(TemporaryDirectory(prefix="paperqa-corpus-"))
        native_manifest = Path(scratch) / "manifest.csv"
        if building:
            fields = ("file_location", "docname", "doc_id", "title", "citation", "fields_to_overwrite_from_metadata")
            with native_manifest.open("w", encoding="utf-8", newline="") as stream:
                writer = csv.writer(stream)
                writer.writerow(fields)
                for sid, entry in entries.items():
                    writer.writerow((relative[sid], sid, sid, entry["title"], entry["citation"], "dockey"))
            loaded = await maybe_get_manifest(AsyncPath(native_manifest))
            for sid, entry in entries.items():
                if loaded.get(relative[sid], {}).get("citation") != entry["citation"]:
                    raise ValueError("PaperQA could not read its local CSV. Launch Python with -X utf8.")
        settings = settings_type(
            embedding="sparse" if args.embedding == "sparse" else SILICONFLOW_MODEL,
            embedding_config={"ndim": DIMENSIONS} if args.embedding == "sparse" else None,
            parsing={
                "multimodal": False, "use_doc_details": False,
                "reader_config": {"chunk_chars": CHUNK_CHARS, "overlap": OVERLAP},
            },
            agent={"index": {
                "name": name, "paper_directory": root, "index_directory": index_root,
                "manifest_file": native_manifest, "concurrency": 1,
                "files_filter": lambda path: Path(path).resolve() in selected_paths,
            }},
        )
        index = await get_directory_index(settings, build=building)
        saved_locations = await index.index_files
        if set(saved_locations) != set(relative.values()):
            raise ValueError("The saved index does not cover the selected ready sources.")
        collections = {}
        for sid, loc in relative.items():
            saved = await index.get_saved_object(loc)
            if not isinstance(saved, Docs) or not saved.texts or saved.docnames != {sid}:
                raise ValueError(f"{sid}: no valid indexed text. Check access, file contents or OCR.")
            if any(t.doc.citation != entries[sid]["citation"] for t in saved.texts):
                raise ValueError(f"{sid}: the indexed citation does not match its manifest entry.")
            collections[sid] = saved.texts

        if args.command != "search":
            return {"index": name, "sources": {sid: len(texts) for sid, texts in collections.items()}}
        source_ids = list(dict.fromkeys(args.source or entries))
        docs = Docs(texts=[text for sid in source_ids for text in collections[sid]])
        hits = await docs.retrieve_texts(args.question, k=args.limit, settings=settings)
    return [
        {
            "source_id": hit.doc.docname,
            "title": entries[hit.doc.docname]["title"],
            "citation": hit.doc.citation,
            "file": str(locations[hit.doc.docname]),
            "url": entries[hit.doc.docname]["url"],
            "chunk": hit.name,
            "text": hit.text,
        }
        for hit in hits
    ]


def print_json(value):
    print(json.dumps(value, ensure_ascii=False, indent=2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project", type=Path, required=True)
    parser.add_argument(
        "--embedding", choices=["sparse", "siliconflow"], default="sparse",
        help="Use local keyword vectors or opt into SiliconFlow BGE-M3.",
    )
    commands = parser.add_subparsers(dest="command", required=True)
    commands.add_parser("check")
    commands.add_parser("build")
    commands.add_parser("status")
    search = commands.add_parser("search")
    search.add_argument("question")
    search.add_argument("--source", action="append")
    search.add_argument("--limit", type=int, default=6)
    args = parser.parse_args()

    project = args.project.resolve()
    root, catalog = read_catalog(project)
    pending, invalid = inspection(root, catalog)
    ready = {e["source_id"]: e for e in catalog if e["status"] == "ready"}
    if pending:
        print_json({"stage": "awaiting_sources", "manual": pending, "missing_ready": invalid})
        return 2
    if invalid or args.command == "check":
        print_json({"manual": [], "missing_ready": invalid, "ready": list(ready)})
        return int(bool(invalid))
    if not ready:
        raise ValueError("No verified local sources marked ready.")
    if args.command == "search":
        unknown = set(args.source or []) - ready.keys()
        if unknown or args.limit < 1 or not args.question.strip():
            raise ValueError(f"Provide a nonempty query, a positive limit and ready source IDs. Unknown IDs: {sorted(unknown)}")
    print_json(asyncio.run(paperqa_command(args, project, root, ready)))
    return 0


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    logging.getLogger("pypdf").setLevel(logging.ERROR)
    try:
        sys.exit(main())
    except (ImportError, OSError, ValueError) as exc:
        parser_error = f"{type(exc).__name__}: {exc}"
        print(parser_error, file=sys.stderr)
        sys.exit(1)
