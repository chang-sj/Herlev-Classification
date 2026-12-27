"""原路径不存在时，在代码目录和上一级产物目录里按路径后缀找回文件或目录。

只接受「最长且唯一」的后缀匹配。同名权重（例如多处 fold0.pth）对不上更长的
父目录时不会猜，避免把专家权重和 PGU 权重用混。

压缩包里的内容也算已有产物：对上之后先解压到压缩包所在目录，再返回解压后的路径。
"""
from __future__ import annotations

import os
import shutil
import zipfile
from pathlib import Path

_SKIP_DIRS = {".git", "__pycache__", ".venv", "venv", ".mypy_cache", ".pytest_cache"}
_FILE_SUFFIXES = {
    ".pth",
    ".pt",
    ".pkl",
    ".json",
    ".png",
    ".bmp",
    ".jpg",
    ".jpeg",
    ".txt",
    ".md",
    ".zip",
    ".csv",
}

_INDEX: list[tuple[tuple[str, ...], Path, bool]] | None = None
_ZIP_INDEX: list[tuple[Path, tuple[str, ...], bool]] | None = None
_EXTRACTED_ZIPS: set[Path] = set()
_ANNOUNCED: set[tuple[str, str]] = set()


def find_repo_root(start: Path | None = None) -> Path:
    """向上找同时包含分类包和 PGU 工程的目录。"""
    here = (start or Path(__file__)).resolve()
    if here.is_file():
        here = here.parent
    for base in [here, *here.parents]:
        if (base / "cervical_cell_classify").is_dir() and (base / "pgu_net").is_dir():
            return base
    return Path(__file__).resolve().parent


def find_search_root(start: Path | None = None) -> Path:
    """查找范围含代码目录；分类权重和分割缓存若在上一级，则连上一级一起找。"""
    code = find_repo_root(start)
    parent = code.parent
    if parent == code:
        return code
    markers = (
        "seg_cache",
        "checkpoints",
        "results",
    )
    if any((parent / name).exists() for name in markers):
        return parent
    return code


def _parts(path: Path) -> tuple[str, ...]:
    raw = path.parts
    if raw and (raw[0].endswith(":\\") or raw[0].endswith(":") or raw[0] in ("/", "\\")):
        raw = raw[1:]
    return tuple(part.casefold() for part in raw if part not in ("/", "\\"))


def _infer_kind(path: Path) -> str:
    return "file" if path.suffix.lower() in _FILE_SUFFIXES else "dir"


def _index(root: Path) -> list[tuple[tuple[str, ...], Path, bool]]:
    global _INDEX
    if _INDEX is not None:
        return _INDEX
    rows: list[tuple[tuple[str, ...], Path, bool]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS and not name.startswith(".")]
        base = Path(dirpath)
        for name in dirnames:
            path = base / name
            rel = path.relative_to(root)
            rows.append((tuple(part.casefold() for part in rel.parts), path, True))
        for name in filenames:
            path = base / name
            rel = path.relative_to(root)
            rows.append((tuple(part.casefold() for part in rel.parts), path, False))
    _INDEX = rows
    return rows


def _announce(original: Path, found: Path) -> None:
    key = (str(original), str(found))
    if key in _ANNOUNCED:
        return
    _ANNOUNCED.add(key)
    print(f"[path] 原路径不存在，改用仓库内匹配: {found}")
    print(f"       原路径: {original}")


def _zip_index(root: Path) -> list[tuple[Path, tuple[str, ...], bool]]:
    global _ZIP_INDEX
    if _ZIP_INDEX is not None:
        return _ZIP_INDEX
    rows: list[tuple[Path, tuple[str, ...], bool]] = []
    for dirpath, dirnames, filenames in os.walk(root):
        dirnames[:] = [name for name in dirnames if name not in _SKIP_DIRS and not name.startswith(".")]
        for name in filenames:
            if not name.lower().endswith(".zip"):
                continue
            zip_path = Path(dirpath) / name
            try:
                with zipfile.ZipFile(zip_path) as archive:
                    members = [item.replace("\\", "/") for item in archive.namelist()]
            except (zipfile.BadZipFile, OSError):
                continue
            dirs: set[tuple[str, ...]] = set()
            files: list[tuple[str, ...]] = []
            for member in members:
                if not member or member.endswith("/"):
                    cleaned = tuple(part.casefold() for part in member.strip("/").split("/") if part)
                    if cleaned:
                        dirs.add(cleaned)
                    continue
                parts = tuple(part.casefold() for part in member.split("/") if part)
                if not parts:
                    continue
                files.append(parts)
                for length in range(1, len(parts)):
                    dirs.add(parts[:length])
            for parts in dirs:
                rows.append((zip_path, parts, True))
            for parts in files:
                rows.append((zip_path, parts, False))
    _ZIP_INDEX = rows
    return rows


def _zip_top_names(zip_path: Path) -> set[str]:
    tops: set[str] = set()
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/").strip("/")
            if not name:
                continue
            tops.add(name.split("/", 1)[0])
    return tops


def _extract_plan(zip_path: Path) -> tuple[Path, str | None]:
    """解压到压缩包所在目录。

    若压缩包里只有一个顶层文件夹，且和所在目录同名（例如把含 data/ 的包再解进 data/），
    则去掉这一层，避免变成 data/data。
    """
    parent = zip_path.resolve().parent
    tops = _zip_top_names(zip_path)
    if len(tops) == 1:
        top = next(iter(tops))
        if parent.name.casefold() == top.casefold():
            return parent, top
    return parent, None


def _safe_extract(zip_path: Path, dest: Path, strip_prefix: str | None) -> None:
    dest = dest.resolve()
    dest.mkdir(parents=True, exist_ok=True)
    prefix = ""
    if strip_prefix:
        prefix = strip_prefix.replace("\\", "/").strip("/") + "/"
    with zipfile.ZipFile(zip_path) as archive:
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if not name:
                continue
            rel = name
            if prefix:
                folded = rel.casefold()
                prefix_folded = prefix.casefold()
                bare = prefix_folded.rstrip("/")
                if folded.rstrip("/") == bare:
                    continue
                if not folded.startswith(prefix_folded):
                    raise ValueError(f"压缩包内容不在预期根目录 {strip_prefix} 下: {name}")
                rel = rel[len(prefix):]
            if not rel:
                continue
            member = Path(rel)
            if rel.startswith("/") or member.is_absolute() or ".." in member.parts:
                raise ValueError(f"压缩包路径不安全，已拒绝解压: {zip_path} -> {name}")
            target = (dest / member).resolve()
            if target != dest and dest not in target.parents:
                raise ValueError(f"压缩包路径超出目标目录，已拒绝解压: {name}")
        print(f"[path] 压缩包中已有内容，先解压再使用: {zip_path}")
        print(f"       解压到: {dest}")
        if strip_prefix:
            print(f"       压缩包根目录与所在文件夹同名（{strip_prefix}），已去掉这一层，避免嵌套")
        for info in archive.infolist():
            name = info.filename.replace("\\", "/")
            if not name:
                continue
            rel = name
            if prefix:
                folded = rel.casefold()
                if folded.rstrip("/") == prefix.casefold().rstrip("/"):
                    continue
                rel = rel[len(prefix):]
            if not rel:
                continue
            target = (dest / Path(rel)).resolve()
            if info.is_dir() or name.endswith("/"):
                target.mkdir(parents=True, exist_ok=True)
                continue
            target.parent.mkdir(parents=True, exist_ok=True)
            with archive.open(info) as src, open(target, "wb") as out:
                shutil.copyfileobj(src, out)


def _extract_from_zip(original: Path, kind: str) -> Path | None:
    parts = _parts(original)
    if not parts:
        return None
    root = find_search_root()
    for length in range(len(parts), 0, -1):
        suffix = parts[-length:]
        hits: list[tuple[Path, tuple[str, ...]]] = []
        for zip_path, member_parts, is_dir in _zip_index(root):
            if kind == "dir" and not is_dir:
                continue
            if kind == "file" and is_dir:
                continue
            if len(member_parts) >= length and member_parts[-length:] == suffix:
                hits.append((zip_path, member_parts))
        if not hits:
            continue
        unique_zips = {zip_path.resolve() for zip_path, _member in hits}
        distinct_members = {member for _zip_path, member in hits}
        if len(unique_zips) != 1 or len(distinct_members) != 1:
            return None
        zip_path = hits[0][0]
        member_parts = hits[0][1]
        dest, strip_prefix = _extract_plan(zip_path)
        if zip_path.resolve() not in _EXTRACTED_ZIPS:
            _safe_extract(zip_path, dest, strip_prefix)
            _EXTRACTED_ZIPS.add(zip_path.resolve())
            global _INDEX
            _INDEX = None
        lookup = member_parts
        if strip_prefix and lookup and lookup[0] == strip_prefix.casefold():
            lookup = lookup[1:]
        extracted = dest if not lookup else _child_matching(dest, lookup)
        if extracted is not None and extracted.exists():
            return extracted.resolve()
        return None
    return None


def _child_matching(dest: Path, member_parts: tuple[str, ...]) -> Path | None:
    current = dest
    for part in member_parts:
        if not current.is_dir():
            return None
        match = next((child for child in current.iterdir() if child.name.casefold() == part), None)
        if match is None:
            return None
        current = match
    return current


def resolve_existing(path: Path | str, *, kind: str | None = None) -> Path:
    """路径存在则原样返回；否则在仓库或压缩包中找最长且唯一的后缀匹配。

    压缩包命中时会先解压到压缩包所在目录。找不到或有多个候选时，返回原来的路径。
    """
    original = Path(path)
    want = kind or _infer_kind(original)
    if original.exists():
        return original.resolve()

    root = find_search_root()
    parts = _parts(original)
    if not parts:
        return original

    hits_at: list[Path] = []
    matched = False
    for length in range(len(parts), 0, -1):
        suffix = parts[-length:]
        hits: list[Path] = []
        for rel_parts, candidate, is_dir in _index(root):
            if want == "dir" and not is_dir:
                continue
            if want == "file" and is_dir:
                continue
            if len(rel_parts) >= length and rel_parts[-length:] == suffix:
                hits.append(candidate)
        if not hits:
            continue
        matched = True
        hits_at = hits
        break

    if matched and len(hits_at) == 1:
        found = hits_at[0].resolve()
        _announce(original, found)
        return found

    extracted = _extract_from_zip(original, want)
    if extracted is not None and extracted.exists():
        if extracted.resolve() != original:
            _announce(original, extracted)
        return extracted
    return original


def locate_file(path: Path | str) -> Path:
    original = Path(path)
    if original.is_file():
        return original.resolve()
    found = resolve_existing(original, kind="file")
    return found if found.is_file() else original


def relocate_args(args, *names: str) -> None:
    """把 argparse 里还不存在的路径参数改到仓库中找到的位置。"""
    for name in names:
        value = getattr(args, name, None)
        if value is None or value == "":
            continue
        found = resolve_existing(value)
        if not Path(found).exists():
            continue
        if isinstance(value, Path):
            if value.exists() and value.resolve() == Path(found).resolve():
                continue
            setattr(args, name, Path(found))
        else:
            if Path(str(value)).exists() and Path(str(value)).resolve() == Path(found).resolve():
                continue
            setattr(args, name, str(found))
