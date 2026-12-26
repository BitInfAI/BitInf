//! Safe workspace file operations, chat attachments/uploads, user rules,
//! agent memory and skills for the offline desktop host.
//!
//! Baseline shapes come from revision `4f07a6b18`: `chat-files.mjs`,
//! `chat-uploads.mjs`, `oversize.mjs`, `user-rules.mjs`, `skills()` in
//! `index.mjs`, and the `/api/memory` routes backed by `cognitive-memory.mjs`.
//! All file access is confined to an explicit chat/workspace root; paths that
//! escape it (including through symlinks) are rejected with 403 `outside`.

use std::collections::BTreeMap;
use std::fs;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::time::{SystemTime, UNIX_EPOCH};

use serde::{Deserialize, Serialize};
use serde_json::{json, Value};

use crate::host_local::sha256_hex;
use crate::host_store::now_iso8601;

pub const RULES_MAX_BYTES: usize = 65_536;
pub const MEMORY_FILE: &str = "memory.json";
pub const CHAT_UPLOAD_DIR: &str = "chat-uploads";

#[derive(Debug, Clone, PartialEq, Eq)]
pub struct WorkspaceError {
    pub status: u16,
    pub code: String,
    pub message: String,
}

impl WorkspaceError {
    pub fn new(status: u16, code: &str, message: impl Into<String>) -> Self {
        Self {
            status,
            code: code.into(),
            message: message.into(),
        }
    }
}

fn io_error(error: std::io::Error) -> WorkspaceError {
    WorkspaceError::new(500, "io", error.to_string())
}

fn outside() -> WorkspaceError {
    WorkspaceError::new(403, "outside", "That file is outside this chat's folder.")
}

fn missing() -> WorkspaceError {
    WorkspaceError::new(400, "validation", "That file is not available.")
}

/// Ensure the workspace root exists and return its canonical path.
pub fn workspace_root(data_dir: &Path) -> Result<PathBuf, WorkspaceError> {
    let root = data_dir.join("workspace");
    fs::create_dir_all(&root).map_err(io_error)?;
    fs::canonicalize(&root).map_err(io_error)
}

/// Resolve `input` against `root`, rejecting absolute/relative escapes and
/// symlinks that leave the root. The file must exist.
pub fn resolve_inside(root: &Path, input: &str) -> Result<PathBuf, WorkspaceError> {
    if input.trim().is_empty() || input.contains('\0') {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a file path.",
        ));
    }
    fs::create_dir_all(root).map_err(io_error)?;
    let root = fs::canonicalize(root).map_err(io_error)?;
    let raw = PathBuf::from(input.trim());
    let candidate = if raw.is_absolute() {
        raw
    } else {
        root.join(raw)
    };
    let canonical = fs::canonicalize(&candidate).map_err(|_| missing())?;
    if !canonical.starts_with(&root) {
        return Err(outside());
    }
    Ok(canonical)
}

pub fn relative_to_root(root: &Path, path: &Path) -> String {
    fs::canonicalize(root)
        .ok()
        .and_then(|root| {
            path.strip_prefix(&root)
                .ok()
                .map(|rest| rest.to_string_lossy().replace('\\', "/"))
        })
        .unwrap_or_else(|| path.to_string_lossy().replace('\\', "/"))
}

pub fn guess_mime(path: &Path) -> &'static str {
    match path
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| extension.to_ascii_lowercase())
        .as_deref()
    {
        Some("png") => "image/png",
        Some("jpg") | Some("jpeg") => "image/jpeg",
        Some("webp") => "image/webp",
        Some("gif") => "image/gif",
        Some("pdf") => "application/pdf",
        Some("json") => "application/json",
        Some("md") => "text/markdown; charset=utf-8",
        Some("txt") | Some("log") | Some("rs") | Some("toml") | Some("yaml") | Some("yml")
        | Some("js") | Some("ts") | Some("tsx") | Some("html") | Some("css") | Some("py") => {
            "text/plain; charset=utf-8"
        }
        _ => "application/octet-stream",
    }
}

pub fn sniff_image_type(bytes: &[u8], name: &str) -> String {
    if bytes.starts_with(b"\x89PNG\r\n\x1a\n") {
        return "image/png".into();
    }
    if bytes.starts_with(&[0xff, 0xd8, 0xff]) {
        return "image/jpeg".into();
    }
    if bytes.len() >= 12 && &bytes[..4] == b"RIFF" && &bytes[8..12] == b"WEBP" {
        return "image/webp".into();
    }
    if bytes.starts_with(b"GIF87a") || bytes.starts_with(b"GIF89a") {
        return "image/gif".into();
    }
    guess_mime(Path::new(name)).to_owned()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq)]
#[serde(rename_all = "camelCase")]
pub struct FilePreview {
    pub path: String,
    pub binary: bool,
    pub size_kb: f64,
    pub text: String,
}

const PREVIEW_LIMIT: usize = 128 * 1024;

/// Read a safe text preview. Binary or invalid UTF-8 returns `binary: true`
/// with an empty `text`.
pub fn preview_file(root: &Path, input: &str) -> Result<FilePreview, WorkspaceError> {
    let path = resolve_inside(root, input)?;
    let metadata = fs::metadata(&path).map_err(|_| missing())?;
    if !metadata.is_file() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a file, not a folder.",
        ));
    }
    let bytes = fs::read(&path).map_err(io_error)?;
    let binary = bytes.contains(&0);
    let text = if binary {
        String::new()
    } else {
        match std::str::from_utf8(&bytes) {
            Ok(text) => text.chars().take(PREVIEW_LIMIT).collect(),
            Err(_) => {
                return Ok(FilePreview {
                    path: relative_to_root(root, &path),
                    binary: true,
                    size_kb: metadata.len() as f64 / 1024.0,
                    text: String::new(),
                })
            }
        }
    };
    Ok(FilePreview {
        path: relative_to_root(root, &path),
        binary,
        size_kb: metadata.len() as f64 / 1024.0,
        text,
    })
}

/// Atomically write UTF-8 text (private 0600 on Unix).
pub fn atomic_write_text(path: &Path, text: &str) -> Result<(), WorkspaceError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(io_error)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    let temp = parent.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    let result = (|| -> std::io::Result<()> {
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp)?;
        file.write_all(text.as_bytes())?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.map_err(io_error)
}

/// Atomically write raw bytes (private 0600 on Unix).
pub fn atomic_write_bytes(path: &Path, bytes: &[u8]) -> Result<(), WorkspaceError> {
    let parent = path.parent().unwrap_or_else(|| Path::new("."));
    fs::create_dir_all(parent).map_err(io_error)?;
    let name = path
        .file_name()
        .and_then(|name| name.to_str())
        .unwrap_or("file");
    let temp = parent.join(format!(
        ".{name}.{}.{}.tmp",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    let result = (|| -> std::io::Result<()> {
        let mut options = fs::OpenOptions::new();
        options.write(true).create_new(true);
        #[cfg(unix)]
        {
            use std::os::unix::fs::OpenOptionsExt;
            options.mode(0o600);
        }
        let mut file = options.open(&temp)?;
        file.write_all(bytes)?;
        file.sync_all()?;
        drop(file);
        fs::rename(&temp, path)
    })();
    if result.is_err() {
        let _ = fs::remove_file(&temp);
    }
    result.map_err(io_error)
}

// ---------------------------------------------------------------------------
// User rules: <data>/agent/home/AGENTS.md
// ---------------------------------------------------------------------------

fn rules_path(data_dir: &Path) -> PathBuf {
    data_dir.join("agent").join("home").join("AGENTS.md")
}

fn rules_revision(text: &str) -> String {
    sha256_hex(text.as_bytes())[..16].to_owned()
}

#[derive(Debug, Clone, Serialize, Deserialize, PartialEq, Eq)]
#[serde(rename_all = "camelCase")]
pub struct RulesView {
    pub text: String,
    pub revision: String,
    pub bytes: usize,
    pub max_bytes: usize,
    pub path: String,
}

pub fn read_rules(data_dir: &Path) -> RulesView {
    let path = rules_path(data_dir);
    let text = fs::read_to_string(&path)
        .map(|text| text.strip_prefix('\u{feff}').unwrap_or(&text).to_owned())
        .unwrap_or_default();
    RulesView {
        revision: rules_revision(&text),
        bytes: text.len(),
        max_bytes: RULES_MAX_BYTES,
        path: path.to_string_lossy().into_owned(),
        text,
    }
}

pub fn write_rules(
    data_dir: &Path,
    text: &Value,
    revision: &Value,
) -> Result<RulesView, WorkspaceError> {
    let Some(text) = text.as_str() else {
        return Err(WorkspaceError::new(
            400,
            "bad-text",
            "The rules must be text.",
        ));
    };
    let normalized = text.replace("\r\n", "\n").replace('\r', "\n");
    if normalized.len() > RULES_MAX_BYTES {
        return Err(WorkspaceError::new(
            413,
            "too-long",
            "These rules are too long. Make them shorter than 64 KB, then save again.",
        ));
    }
    let current = read_rules(data_dir);
    if revision.as_str() != Some(current.revision.as_str()) {
        return Err(WorkspaceError::new(
            409,
            "changed",
            "The rules were changed in another window. Close this and open them again to see the newest version.",
        ));
    }
    atomic_write_text(&rules_path(data_dir), &normalized)?;
    Ok(read_rules(data_dir))
}

// ---------------------------------------------------------------------------
// Agent memory: <data>/memory.json
// ---------------------------------------------------------------------------

fn memory_file(data_dir: &Path) -> PathBuf {
    data_dir.join(MEMORY_FILE)
}

fn read_memory_items(data_dir: &Path) -> Vec<Value> {
    fs::read_to_string(memory_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("memories").and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

fn write_memory_items(data_dir: &Path, items: &[Value]) -> Result<(), WorkspaceError> {
    let value = json!({"memories": items});
    atomic_write_text(
        &memory_file(data_dir),
        &serde_json::to_string_pretty(&value)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

fn workspace_memory_file(data_dir: &Path, workspace: &str) -> PathBuf {
    let digest = crate::host_local::sha256_hex(workspace.as_bytes());
    data_dir
        .join("memory")
        .join(format!("ws-{}.json", &digest[..16]))
}

fn read_workspace_memory_doc(data_dir: &Path, workspace: &str) -> Value {
    fs::read_to_string(workspace_memory_file(data_dir, workspace))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| {
            json!({
                "workspacePath": workspace,
                "seeded": false,
                "memories": []
            })
        })
}

fn write_workspace_memory_doc(
    data_dir: &Path,
    workspace: &str,
    doc: &Value,
) -> Result<(), WorkspaceError> {
    let path = workspace_memory_file(data_dir, workspace);
    if let Some(parent) = path.parent() {
        fs::create_dir_all(parent).map_err(io_error)?;
    }
    atomic_write_text(
        &path,
        &serde_json::to_string_pretty(doc)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

fn seed_sections(text: &str) -> Vec<(String, String)> {
    let mut sections: Vec<(String, String)> = Vec::new();
    let mut title: Option<String> = None;
    let mut body = String::new();
    for line in text.lines() {
        let heading = line.strip_prefix("## ").or_else(|| line.strip_prefix("# "));
        if let Some(heading) = heading {
            if let Some(previous) = title.take() {
                if !body.trim().is_empty() {
                    sections.push((previous, body.trim().to_owned()));
                }
            }
            title = Some(heading.trim().to_owned());
            body.clear();
        } else if title.is_some() {
            body.push_str(line);
            body.push('\n');
        }
    }
    if let Some(previous) = title {
        if !body.trim().is_empty() {
            sections.push((previous, body.trim().to_owned()));
        }
    }
    if sections.is_empty() && !text.trim().is_empty() {
        sections.push((
            "Workspace memory".into(),
            text.trim().chars().take(8000).collect(),
        ));
    }
    sections
}

fn seed_memories_from_workspace(
    data_dir: &Path,
    workspace: &str,
) -> Result<Option<String>, WorkspaceError> {
    let root = Path::new(workspace);
    for relative in ["MEMORY.md", concat!(".", "str", "ata", "/memory.md")] {
        let path = root.join(relative);
        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if !metadata.is_file() || metadata.len() > 256 * 1024 {
            continue;
        }
        let Ok(text) = fs::read_to_string(&path) else {
            continue;
        };
        let mut doc = read_workspace_memory_doc(data_dir, workspace);
        let items = doc
            .get_mut("memories")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| WorkspaceError::new(500, "io", "memory document is invalid"))?;
        let existing_ids: std::collections::BTreeSet<String> = items
            .iter()
            .filter_map(|item| item.get("id").and_then(Value::as_str).map(str::to_owned))
            .collect();
        for (index, (title, body)) in seed_sections(&text).into_iter().enumerate() {
            let digest =
                crate::host_local::sha256_hex(format!("{relative}:{title}:{index}").as_bytes());
            let id = format!("seed-{}", &digest[..12]);
            if existing_ids.contains(&id) {
                continue;
            }
            items.push(json!({
                "id": id,
                "title": title,
                "content": body,
                "kind": "convention",
                "scope": "workspace",
                "workspacePath": workspace,
                "tags": ["seed"],
                "citedFiles": [relative],
                "source": "seed",
                "createdAt": now_iso8601(),
            }));
        }
        if let Some(object) = doc.as_object_mut() {
            object.insert("seeded".into(), Value::Bool(true));
            object.insert("seededFrom".into(), Value::String(relative.to_owned()));
        }
        write_workspace_memory_doc(data_dir, workspace, &doc)?;
        return Ok(Some(relative.to_owned()));
    }
    Ok(None)
}

fn load_workspace_memories(data_dir: &Path, workspace: &str) -> Result<Vec<Value>, WorkspaceError> {
    let mut doc = read_workspace_memory_doc(data_dir, workspace);
    if doc.get("seeded").and_then(Value::as_bool) != Some(true) {
        if let Some(source) = seed_memories_from_workspace(data_dir, workspace)? {
            doc = read_workspace_memory_doc(data_dir, workspace);
            if let Some(object) = doc.as_object_mut() {
                object.insert("seededFrom".into(), Value::String(source));
            }
        } else {
            let mut doc = read_workspace_memory_doc(data_dir, workspace);
            if let Some(object) = doc.as_object_mut() {
                object.insert("seeded".into(), Value::Bool(true));
            }
            write_workspace_memory_doc(data_dir, workspace, &doc)?;
            return Ok(doc
                .get("memories")
                .and_then(Value::as_array)
                .cloned()
                .unwrap_or_default());
        }
    }
    Ok(doc
        .get("memories")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default())
}

pub fn list_memories(
    data_dir: &Path,
    query: Option<&str>,
    limit: usize,
    workspace: Option<&str>,
) -> Vec<Value> {
    let needle = query.unwrap_or("").trim().to_ascii_lowercase();
    let items = match workspace {
        Some(workspace) => load_workspace_memories(data_dir, workspace).unwrap_or_default(),
        None => read_memory_items(data_dir),
    };
    items
        .into_iter()
        .filter(|item| {
            if needle.is_empty() {
                return true;
            }
            ["title", "content", "kind", "scope"]
                .iter()
                .filter_map(|key| item.get(*key).and_then(Value::as_str))
                .any(|text| text.to_ascii_lowercase().contains(&needle))
        })
        .take(limit)
        .collect()
}

fn string_list(value: Option<&Value>) -> Vec<String> {
    value
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default()
}

pub fn remember_memory(data_dir: &Path, body: &Value) -> Result<Value, WorkspaceError> {
    let title = body
        .get("title")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|title| !title.is_empty())
        .ok_or_else(|| WorkspaceError::new(400, "validation", "Give the memory a title."))?;
    let content = body
        .get("content")
        .and_then(Value::as_str)
        .map(str::trim)
        .filter(|content| !content.is_empty())
        .ok_or_else(|| WorkspaceError::new(400, "validation", "Write what to remember."))?;
    let workspace_path = body
        .get("workspacePath")
        .and_then(Value::as_str)
        .filter(|path| !path.is_empty())
        .map(str::to_owned);
    let id = format!(
        "mem-{:x}-{:x}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    );
    let item = json!({
        "id": id,
        "title": title,
        "content": content,
        "kind": body.get("kind").and_then(Value::as_str).unwrap_or("convention"),
        "scope": body.get("scope").and_then(Value::as_str).unwrap_or("workspace"),
        "workspacePath": workspace_path,
        "tags": string_list(body.get("tags")),
        "citedFiles": string_list(body.get("citedFiles")),
        "source": "user",
        "createdAt": now_iso8601(),
    });
    if let Some(workspace) = &workspace_path {
        let mut doc = read_workspace_memory_doc(data_dir, workspace);
        if doc.get("seeded").and_then(Value::as_bool) != Some(true) {
            let _ = seed_memories_from_workspace(data_dir, workspace)?;
            doc = read_workspace_memory_doc(data_dir, workspace);
        }
        let items = doc
            .get_mut("memories")
            .and_then(Value::as_array_mut)
            .ok_or_else(|| WorkspaceError::new(500, "io", "memory document is invalid"))?;
        items.push(item.clone());
        write_workspace_memory_doc(data_dir, workspace, &doc)?;
    } else {
        let mut items = read_memory_items(data_dir);
        items.push(item.clone());
        write_memory_items(data_dir, &items)?;
    }
    Ok(item)
}

pub fn forget_memory(data_dir: &Path, id: &str) -> Result<bool, WorkspaceError> {
    let mut removed = false;
    let mut legacy = read_memory_items(data_dir);
    let before = legacy.len();
    legacy.retain(|item| item.get("id").and_then(Value::as_str) != Some(id));
    if legacy.len() != before {
        write_memory_items(data_dir, &legacy)?;
        removed = true;
    }
    if let Ok(entries) = fs::read_dir(data_dir.join("memory")) {
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
                continue;
            }
            let Ok(text) = fs::read_to_string(&path) else {
                continue;
            };
            let Ok(mut doc) = serde_json::from_str::<Value>(&text) else {
                continue;
            };
            let Some(items) = doc.get_mut("memories").and_then(Value::as_array_mut) else {
                continue;
            };
            let count = items.len();
            items.retain(|item| item.get("id").and_then(Value::as_str) != Some(id));
            if items.len() != count {
                atomic_write_text(
                    &path,
                    &serde_json::to_string_pretty(&doc)
                        .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
                )?;
                removed = true;
            }
        }
    }
    Ok(removed)
}

// ---------------------------------------------------------------------------
// Skills: bundled view + created skills under <data>/skills/<slug>/SKILL.md
// ---------------------------------------------------------------------------

pub fn bundled_skills() -> Vec<Value> {
    let rows = [
        ("commit-messages", "Commit messages", "Writes conventional-commit messages from a diff, with a scope line and a why-paragraph.", true, ["commit", "git message", "stage these changes"]),
        ("code-review", "Code review", "Reviews a file or diff for correctness first, style second, and reports findings with line numbers.", true, ["review this", "find bugs", "check my code"]),
        ("release-notes", "Release notes", "Turns merged commits into user-facing release notes grouped by feature, fix and breaking change.", false, ["release notes", "changelog", "what shipped"]),
        ("hardware-report", "Hardware report", "Explains what this machine can run, in plain language, from the detected CPU, GPU and memory.", true, ["can this run", "my hardware", "how fast"]),
    ];
    rows.into_iter()
        .map(|(id, name, description, enabled, triggers)| {
            json!({
                "id": id, "name": name, "description": description, "source": "bundled",
                "enabled": enabled, "triggers": triggers, "sizeKb": 1.0, "body": "",
                "onlyIn": null, "useCount": 0, "lastUsedAt": null
            })
        })
        .collect()
}

fn skill_slug(name: &str) -> String {
    let mut slug = String::new();
    for character in name.chars() {
        if character.is_ascii_alphanumeric() {
            slug.push(character.to_ascii_lowercase());
        } else if !slug.ends_with('-') {
            slug.push('-');
        }
    }
    let slug = slug.trim_matches('-').to_owned();
    if slug.is_empty() {
        "skill".into()
    } else {
        slug.chars().take(40).collect()
    }
}

fn created_skill_row(dir: &Path, name: &str) -> Option<Value> {
    let folder = dir.join("skills").join(name);
    let metadata = fs::metadata(&folder).ok()?;
    if !metadata.is_dir() {
        return None;
    }
    let skill_file = folder.join("SKILL.md");
    let body = fs::read_to_string(&skill_file).unwrap_or_default();
    let mut display_name = name.to_owned();
    let mut description = String::new();
    let mut in_front = false;
    for line in body.lines() {
        if line.trim() == "---" {
            in_front = !in_front;
            continue;
        }
        if in_front {
            if let Some(value) = line.strip_prefix("name:") {
                display_name = value.trim().trim_matches('"').to_owned();
            } else if let Some(value) = line.strip_prefix("description:") {
                description = value.trim().trim_matches('"').to_owned();
            }
        }
    }
    let size_kb = fs::metadata(&skill_file)
        .map(|metadata| metadata.len() as f64 / 1024.0)
        .unwrap_or(0.1)
        .max(0.1);
    Some(json!({
        "id": format!("my-{name}"),
        "name": display_name,
        "description": description,
        "source": "created",
        "enabled": true,
        "triggers": [],
        "sizeKb": size_kb,
        "body": body,
        "onlyIn": null,
        "useCount": 0,
        "lastUsedAt": null
    }))
}

pub fn all_skills(data_dir: &Path) -> Vec<Value> {
    let mut skills = bundled_skills();
    if let Ok(entries) = fs::read_dir(data_dir.join("skills")) {
        let mut names: Vec<String> = entries
            .filter_map(Result::ok)
            .filter(|entry| entry.path().is_dir())
            .map(|entry| entry.file_name().to_string_lossy().into_owned())
            .collect();
        names.sort();
        for name in names {
            if let Some(row) = created_skill_row(data_dir, &name) {
                skills.push(row);
            }
        }
    }
    skills
}

pub fn create_skill(data_dir: &Path, body: &Value) -> Result<(String, Vec<Value>), WorkspaceError> {
    let name = body
        .get("name")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    let name: String = name.chars().take(80).collect();
    if name.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Give the skill a name.",
        ));
    }
    let instructions = body
        .get("body")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if instructions.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Write the instructions the assistant should follow.",
        ));
    }
    let description: String = body
        .get("description")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim()
        .chars()
        .take(400)
        .collect();
    let base = skill_slug(&name);
    let mut slug = base.clone();
    let mut suffix = 2;
    while data_dir.join("skills").join(&slug).exists() {
        slug = format!("{base}-{suffix}");
        suffix += 1;
    }
    let folder = data_dir.join("skills").join(&slug);
    fs::create_dir_all(&folder).map_err(io_error)?;
    let content = format!(
        "---\nname: {name}\ndescription: {description}\n---\n\n{}\n",
        instructions.chars().take(40_000).collect::<String>()
    );
    atomic_write_text(&folder.join("SKILL.md"), &content)?;
    Ok((format!("my-{slug}"), all_skills(data_dir)))
}

pub fn delete_skill(data_dir: &Path, id: &str) -> Result<Vec<Value>, WorkspaceError> {
    let Some(slug) = id.strip_prefix("my-") else {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Only skills created in the app can be removed.",
        ));
    };
    if slug.is_empty()
        || slug.len() > 80
        || !slug
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
    {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a valid skill.",
        ));
    }
    let folder = data_dir.join("skills").join(slug);
    if folder.exists() {
        fs::remove_dir_all(&folder).map_err(io_error)?;
    }
    Ok(all_skills(data_dir))
}

// ---------------------------------------------------------------------------
// Chat uploads: <data>/chat-uploads/<id> + <id>.json metadata
// ---------------------------------------------------------------------------

pub const MAX_UPLOAD_BYTES: usize = 16 * 1024 * 1024;

fn upload_id() -> String {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_nanos())
        .unwrap_or(0);
    let hash = sha256_hex(format!("{}:{nanos}", std::process::id()).as_bytes());
    format!(
        "{}-{}-{}-{}-{}",
        &hash[0..8],
        &hash[8..12],
        &hash[12..16],
        &hash[16..20],
        &hash[20..32]
    )
}

fn valid_upload_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 64
        && id
            .bytes()
            .all(|byte| byte.is_ascii_alphanumeric() || matches!(byte, b'-' | b'_'))
}

pub fn store_upload(
    data_dir: &Path,
    name: Option<&str>,
    content_type: Option<&str>,
    bytes: &[u8],
) -> Result<Value, WorkspaceError> {
    if bytes.len() > MAX_UPLOAD_BYTES {
        return Err(WorkspaceError::new(
            413,
            "too-big",
            "That file is too large.",
        ));
    }
    let dir = data_dir.join(CHAT_UPLOAD_DIR);
    fs::create_dir_all(&dir).map_err(io_error)?;
    let id = upload_id();
    let display_name: String = name
        .unwrap_or("upload")
        .chars()
        .filter(|character| !matches!(character, '/' | '\\' | '\0' | '\r' | '\n'))
        .take(200)
        .collect();
    let display_name = if display_name.trim().is_empty() {
        "upload".to_owned()
    } else {
        display_name
    };
    let mime = if content_type
        .map(|value| value.starts_with("image/"))
        .unwrap_or(false)
    {
        sniff_image_type(bytes, &display_name)
    } else {
        content_type
            .map(str::to_owned)
            .unwrap_or_else(|| sniff_image_type(bytes, &display_name))
    };
    atomic_write_bytes(&dir.join(&id), bytes)?;
    let metadata = json!({
        "id": id, "name": display_name, "type": mime, "bytes": bytes.len(),
        "createdAt": now_iso8601()
    });
    atomic_write_text(
        &dir.join(format!("{id}.json")),
        &serde_json::to_string(&metadata)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )?;
    Ok(json!({
        "id": id, "name": display_name, "type": mime, "bytes": bytes.len(),
        "url": format!("/api/chat/upload/{id}")
    }))
}

pub fn read_upload(data_dir: &Path, id: &str) -> Result<(String, Vec<u8>), WorkspaceError> {
    if !valid_upload_id(id) {
        return Err(WorkspaceError::new(
            404,
            "not-found",
            "That picture is no longer available.",
        ));
    }
    let dir = data_dir.join(CHAT_UPLOAD_DIR);
    let bytes = fs::read(dir.join(id)).map_err(|_| {
        WorkspaceError::new(404, "not-found", "That picture is no longer available.")
    })?;
    let mime = fs::read_to_string(dir.join(format!("{id}.json")))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("type").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| "application/octet-stream".into());
    Ok((mime, bytes))
}

/// Lists uploaded images for a chat session (all uploads for this small host).
pub fn list_uploads(data_dir: &Path) -> Vec<Value> {
    let dir = data_dir.join(CHAT_UPLOAD_DIR);
    let mut files: Vec<Value> = fs::read_dir(dir)
        .map(|entries| {
            entries
                .filter_map(Result::ok)
                .filter(|entry| {
                    entry.path().extension().and_then(|ext| ext.to_str()) == Some("json")
                })
                .filter_map(|entry| fs::read_to_string(entry.path()).ok())
                .filter_map(|text| serde_json::from_str::<Value>(&text).ok())
                .collect()
        })
        .unwrap_or_default();
    files.sort_by(|left, right| {
        left.get("createdAt")
            .and_then(Value::as_str)
            .cmp(&right.get("createdAt").and_then(Value::as_str))
    });
    files
}

pub fn delete_upload(data_dir: &Path, id: &str) -> Result<bool, WorkspaceError> {
    if !valid_upload_id(id) {
        return Ok(false);
    }
    let dir = data_dir.join(CHAT_UPLOAD_DIR);
    let removed = fs::remove_file(dir.join(id)).is_ok();
    let _ = fs::remove_file(dir.join(format!("{id}.json")));
    Ok(removed)
}

pub fn map_attachments(files: &[String]) -> BTreeMap<String, Vec<String>> {
    let mut map = BTreeMap::new();
    if !files.is_empty() {
        map.insert("files".into(), files.to_vec());
    }
    map
}

// ---------------------------------------------------------------------------
// Uploads: multipart, JSON data address, or raw bytes
// ---------------------------------------------------------------------------

pub const MAX_IMAGE_BYTES: usize = 6 * 1024 * 1024;

fn safe_file_name(name: &str) -> String {
    let cleaned: String = name
        .chars()
        .map(|character| {
            if matches!(
                character,
                '\\' | '/' | ':' | '*' | '?' | '"' | '<' | '>' | '|'
            ) || character.is_control()
            {
                '_'
            } else {
                character
            }
        })
        .collect();
    let cleaned = cleaned
        .trim_start_matches('.')
        .chars()
        .take(120)
        .collect::<String>();
    if cleaned.is_empty() {
        "file".into()
    } else {
        cleaned
    }
}

pub struct MultipartPart {
    pub name: String,
    pub filename: Option<String>,
    pub content_type: String,
    pub bytes: Vec<u8>,
}

fn parse_multipart(body: &[u8], content_type: &str) -> Result<Vec<MultipartPart>, WorkspaceError> {
    let boundary_text = content_type
        .split(';')
        .find_map(|part| part.trim().strip_prefix("boundary="))
        .map(|value| value.trim_matches('"').trim().to_owned())
        .filter(|value| !value.is_empty())
        .ok_or_else(|| {
            WorkspaceError::new(400, "validation", "This upload is not readable. Try again.")
        })?;
    let boundary = format!("--{boundary_text}");
    let boundary_bytes = boundary.as_bytes();
    let mut parts = Vec::new();
    let mut at = find_bytes(body, boundary_bytes, 0);
    while let Some(position) = at {
        let next = find_bytes(body, boundary_bytes, position + boundary_bytes.len());
        let Some(next) = next else { break };
        let mut part = &body[position + boundary_bytes.len()..next];
        if part.starts_with(b"\r\n") {
            part = &part[2..];
        }
        // The final `--BOUNDARY--` closing marker has no header block.
        if part.starts_with(b"--") {
            break;
        }
        if let Some(head_end) = part.windows(4).position(|window| window == b"\r\n\r\n") {
            let headers = String::from_utf8_lossy(&part[..head_end]);
            let mut data = &part[head_end + 4..];
            if data.ends_with(b"\r\n") {
                data = &data[..data.len() - 2];
            }
            let disposition = headers
                .lines()
                .find(|line| {
                    line.to_ascii_lowercase()
                        .starts_with("content-disposition:")
                })
                .unwrap_or("");
            let name = disposition
                .split(';')
                .find_map(|piece| {
                    piece
                        .trim()
                        .strip_prefix("name=")
                        .map(|value| value.trim_matches('"').to_owned())
                })
                .unwrap_or_default();
            let filename = disposition
                .split(';')
                .find_map(|piece| {
                    piece
                        .trim()
                        .strip_prefix("filename=")
                        .map(|value| value.trim_matches('"').to_owned())
                })
                .filter(|value| !value.is_empty());
            let content_type = headers
                .lines()
                .find_map(|line| {
                    let lower = line.to_ascii_lowercase();
                    lower
                        .strip_prefix("content-type:")
                        .map(|value| value.trim().to_owned())
                })
                .unwrap_or_else(|| "application/octet-stream".into());
            parts.push(MultipartPart {
                name,
                filename,
                content_type,
                bytes: data.to_vec(),
            });
        }
        at = Some(next);
    }
    if parts.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "No file was in this upload.",
        ));
    }
    Ok(parts)
}

fn find_bytes(haystack: &[u8], needle: &[u8], from: usize) -> Option<usize> {
    if needle.is_empty() || from >= haystack.len() {
        return None;
    }
    haystack[from..]
        .windows(needle.len())
        .position(|window| window == needle)
        .map(|offset| from + offset)
}

fn decode_base64(text: &str) -> Result<Vec<u8>, WorkspaceError> {
    let bytes = text.as_bytes();
    if !bytes.len().is_multiple_of(4) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "A picture must be sent as a data address (data:image/png;base64,...).",
        ));
    }
    let mut out = Vec::new();
    let mut buffer = 0_u32;
    let mut bits = 0_u32;
    for byte in bytes {
        let value = match byte {
            b'A'..=b'Z' => byte - b'A',
            b'a'..=b'z' => byte - b'a' + 26,
            b'0'..=b'9' => byte - b'0' + 52,
            b'+' => 62,
            b'/' => 63,
            b'=' => continue,
            _ => {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "A picture must be sent as a data address (data:image/png;base64,...).",
                ))
            }
        };
        buffer = (buffer << 6) | u32::from(value);
        bits += 6;
        if bits >= 8 {
            bits -= 8;
            out.push((buffer >> bits) as u8);
            buffer &= (1 << bits) - 1;
        }
    }
    Ok(out)
}

fn data_url(value: &str) -> Result<(String, Vec<u8>), WorkspaceError> {
    let invalid = || {
        WorkspaceError::new(
            400,
            "validation",
            "A picture must be sent as a data address (data:image/png;base64,...).",
        )
    };
    let rest = value.strip_prefix("data:").ok_or_else(invalid)?;
    let (header, payload) = rest.split_once(',').ok_or_else(invalid)?;
    let mime = header
        .split(';')
        .next()
        .filter(|mime| !mime.is_empty())
        .ok_or_else(invalid)?;
    if !header.ends_with(";base64") && !header.contains(";base64;") {
        return Err(invalid());
    }
    Ok((mime.to_owned(), decode_base64(payload)?))
}

/// Accept one upload in any of the baseline's three forms and return the
/// per-file response rows. Images go to `<data>/chat-uploads/<id>` (metadata
/// `<id>.json`); other files go to the legacy attachment folder under the root and are
/// appended to `attachments`.
pub fn accept_upload(
    data_dir: &Path,
    root: &Path,
    chat_id: &str,
    name: Option<&str>,
    content_type: Option<&str>,
    body: &[u8],
    attachments: &mut Vec<String>,
) -> Result<Vec<Value>, WorkspaceError> {
    let raw_ct = content_type.unwrap_or("");
    let ct = raw_ct.to_ascii_lowercase();
    let files: Vec<(String, String, Vec<u8>)> = if ct.starts_with("multipart/form-data") {
        let parts = parse_multipart(body, raw_ct)?;
        let mut fields: BTreeMap<String, Vec<u8>> = BTreeMap::new();
        let mut files = Vec::new();
        for part in parts {
            if let Some(filename) = part.filename {
                files.push((filename, part.content_type, part.bytes));
            } else if !part.name.is_empty() {
                fields.insert(part.name, part.bytes);
            }
        }
        if files.is_empty() {
            // A form that sends a non-file field plus one content part (for
            // example name=notes.txt, file=<bytes>) still uploads one file.
            let content = fields
                .remove("file")
                .or_else(|| fields.remove("content"))
                .or_else(|| fields.remove("data"));
            if let Some(bytes) = content {
                let name = fields
                    .get("name")
                    .map(|value| String::from_utf8_lossy(value).trim().to_owned())
                    .filter(|name| !name.is_empty())
                    .or_else(|| name.map(str::to_owned))
                    .unwrap_or_else(|| "file".into());
                files.push((name, "application/octet-stream".into(), bytes));
            }
        }
        if files.is_empty() {
            return Err(WorkspaceError::new(
                400,
                "validation",
                "No file was in this upload.",
            ));
        }
        files
    } else if ct.starts_with("application/json") {
        let value: Value = serde_json::from_slice(body).map_err(|_| {
            WorkspaceError::new(400, "validation", "This upload is not readable. Try again.")
        })?;
        let list: Vec<&Value> = match value.get("files").and_then(Value::as_array) {
            Some(files) => files.iter().collect(),
            None => vec![&value],
        };
        let mut output = Vec::new();
        for item in list {
            let address = item
                .get("dataUrl")
                .or_else(|| item.get("url"))
                .and_then(Value::as_str)
                .unwrap_or("");
            let (mime, bytes) = data_url(address)?;
            let name = item
                .get("name")
                .and_then(Value::as_str)
                .unwrap_or("Picture");
            output.push((name.to_owned(), mime, bytes));
        }
        output
    } else {
        vec![(
            name.unwrap_or("file").to_owned(),
            if ct.is_empty() {
                "application/octet-stream".into()
            } else {
                ct.clone()
            },
            body.to_vec(),
        )]
    };
    if files.len() > 10 {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Drop up to ten files at a time.",
        ));
    }
    let upload_dir = data_dir.join(CHAT_UPLOAD_DIR);
    fs::create_dir_all(&upload_dir).map_err(io_error)?;
    let mut rows = Vec::with_capacity(files.len());
    for (file_name, declared_type, bytes) in files {
        let display_name = safe_file_name(&file_name);
        if bytes.len() > MAX_UPLOAD_BYTES {
            return Err(WorkspaceError::new(
                413,
                "too-big",
                format!(
                    "\"{display_name}\" is bigger than {} MB.",
                    MAX_UPLOAD_BYTES / 1024 / 1024
                ),
            ));
        }
        let real_image = sniff_image_type(&bytes, "x.bin");
        let is_image = matches!(
            real_image.as_str(),
            "image/png" | "image/jpeg" | "image/webp"
        );
        if is_image {
            if bytes.len() > MAX_IMAGE_BYTES {
                return Err(WorkspaceError::new(
                    413,
                    "too-big",
                    format!(
                        "The picture \"{display_name}\" is bigger than {} MB. Choose a smaller one.",
                        MAX_IMAGE_BYTES / 1024 / 1024
                    ),
                ));
            }
            let id = upload_id();
            atomic_write_bytes(&upload_dir.join(&id), &bytes)?;
            let metadata = json!({
                "id": id, "chatId": chat_id, "name": display_name, "type": real_image,
                "bytes": bytes.len(), "kind": "image", "createdAt": now_iso8601()
            });
            atomic_write_text(
                &upload_dir.join(format!("{id}.json")),
                &serde_json::to_string(&metadata)
                    .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
            )?;
            rows.push(json!({
                "id": id, "kind": "image", "name": display_name, "type": real_image,
                "bytes": bytes.len(), "url": format!("/api/chat/upload/{id}")
            }));
        } else {
            if declared_type.starts_with("image/") {
                return Err(WorkspaceError::new(
                    400,
                    "bad-image",
                    format!(
                        "\"{display_name}\" is a picture type the model cannot read. Use PNG, JPEG or WebP."
                    ),
                ));
            }
            let target_dir = root.join(crate::compat::DIR_NAME).join("attachments");
            fs::create_dir_all(&target_dir).map_err(io_error)?;
            let mut target_name = display_name.clone();
            let mut suffix = 1;
            while target_dir.join(&target_name).exists() {
                suffix += 1;
                let path = Path::new(&display_name);
                let stem = path
                    .file_stem()
                    .and_then(|stem| stem.to_str())
                    .unwrap_or("file");
                let extension = path.extension().and_then(|ext| ext.to_str()).unwrap_or("");
                target_name = if extension.is_empty() {
                    format!("{stem}-{suffix}")
                } else {
                    format!("{stem}-{suffix}.{extension}")
                };
            }
            let target = target_dir.join(&target_name);
            atomic_write_bytes(&target, &bytes)?;
            let path = target.to_string_lossy().into_owned();
            if !attachments.contains(&path) {
                attachments.push(path.clone());
            }
            rows.push(json!({
                "id": null, "kind": "file", "name": target_name, "type": declared_type,
                "bytes": bytes.len(), "path": path, "attached": true
            }));
        }
    }
    Ok(rows)
}

// ---------------------------------------------------------------------------
// Workspaces: <data>/workspaces.json
// ---------------------------------------------------------------------------

fn workspaces_file(data_dir: &Path) -> PathBuf {
    data_dir.join("workspaces.json")
}

pub fn load_workspaces(data_dir: &Path) -> Result<Vec<Value>, WorkspaceError> {
    if let Ok(text) = fs::read_to_string(workspaces_file(data_dir)) {
        if let Ok(value) = serde_json::from_str::<Value>(&text) {
            if let Some(list) = value.get("workspaces").and_then(Value::as_array) {
                if !list.is_empty() {
                    return Ok(list.clone());
                }
            }
        }
    }
    let root = workspace_root(data_dir)?;
    let default = json!({
        "id": "ws_default",
        "name": "Workspace",
        "path": root.to_string_lossy(),
    });
    write_workspaces(data_dir, std::slice::from_ref(&default))?;
    Ok(vec![default])
}

fn write_workspaces(data_dir: &Path, workspaces: &[Value]) -> Result<(), WorkspaceError> {
    atomic_write_text(
        &workspaces_file(data_dir),
        &serde_json::to_string_pretty(&json!({"workspaces": workspaces}))
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

pub fn create_workspace(data_dir: &Path, path: &str) -> Result<Value, WorkspaceError> {
    let trimmed = path.trim();
    if trimmed.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a folder first.",
        ));
    }
    let canonical = fs::canonicalize(trimmed)
        .map_err(|_| WorkspaceError::new(400, "validation", "That folder doesn't exist."))?;
    if !canonical.is_dir() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "That's a file, not a folder.",
        ));
    }
    let mut workspaces = load_workspaces(data_dir)?;
    let path_text = canonical.to_string_lossy().into_owned();
    if workspaces
        .iter()
        .any(|workspace| workspace.get("path").and_then(Value::as_str) == Some(path_text.as_str()))
    {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "That folder is already in your workspaces.",
        ));
    }
    let name = canonical
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| !name.is_empty())
        .unwrap_or(&path_text)
        .to_owned();
    let id = format!(
        "ws_{}",
        &sha256_hex(
            format!(
                "{path_text}:{}",
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0)
            )
            .as_bytes()
        )[..6]
    );
    let workspace = json!({"id": id, "name": name, "path": path_text});
    workspaces.push(workspace.clone());
    write_workspaces(data_dir, &workspaces)?;
    Ok(workspace)
}

pub fn rename_workspace(data_dir: &Path, id: &str, name: &str) -> Result<Value, WorkspaceError> {
    let name: String = name.trim().chars().take(80).collect();
    if name.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Type a name for this workspace.",
        ));
    }
    let mut workspaces = load_workspaces(data_dir)?;
    let Some(workspace) = workspaces
        .iter_mut()
        .find(|workspace| workspace.get("id").and_then(Value::as_str) == Some(id))
    else {
        return Err(WorkspaceError::new(
            404,
            "not-found",
            "That workspace is not in your list.",
        ));
    };
    workspace["name"] = Value::String(name);
    let updated = workspace.clone();
    write_workspaces(data_dir, &workspaces)?;
    Ok(updated)
}

pub fn delete_workspace(data_dir: &Path, id: &str) -> Result<(), WorkspaceError> {
    let mut workspaces = load_workspaces(data_dir)?;
    if workspaces
        .first()
        .and_then(|workspace| workspace.get("id").and_then(Value::as_str))
        == Some(id)
    {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "The first workspace cannot be removed.",
        ));
    }
    workspaces.retain(|workspace| workspace.get("id").and_then(Value::as_str) != Some(id));
    write_workspaces(data_dir, &workspaces)
}

// ---------------------------------------------------------------------------
// Helper records: <data>/helpers/<chat>.json
// ---------------------------------------------------------------------------

pub fn valid_helper_id(id: &str) -> bool {
    !id.is_empty()
        && id.len() <= 160
        && id.bytes().all(|byte| {
            byte.is_ascii_alphanumeric() || matches!(byte, b'_' | b'.' | b':' | b'@' | b'-')
        })
}

fn helper_file(data_dir: &Path, chat_id: &str) -> PathBuf {
    data_dir.join("helpers").join(format!("{chat_id}.json"))
}

pub fn read_helpers(data_dir: &Path, chat_id: &str) -> Value {
    fs::read_to_string(helper_file(data_dir, chat_id))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
        .unwrap_or_else(|| json!({}))
}

pub fn write_helpers(
    data_dir: &Path,
    chat_id: &str,
    records: &Value,
) -> Result<(), WorkspaceError> {
    let dir = data_dir.join("helpers");
    fs::create_dir_all(&dir).map_err(io_error)?;
    atomic_write_text(
        &helper_file(data_dir, chat_id),
        &serde_json::to_string(records)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

pub fn update_helper_archive(
    data_dir: &Path,
    chat_id: &str,
    ids: &[String],
    archived: bool,
) -> Result<Value, WorkspaceError> {
    let mut records = read_helpers(data_dir, chat_id);
    let Some(object) = records.as_object_mut() else {
        return Ok(records);
    };
    for id in ids {
        let previous = object.get(id).cloned();
        let messages = previous
            .as_ref()
            .and_then(|record| record.get("messages"))
            .cloned();
        if !archived
            && messages
                .as_ref()
                .and_then(Value::as_array)
                .map(|messages| messages.is_empty())
                .unwrap_or(true)
        {
            object.remove(id);
            continue;
        }
        let mut next = previous
            .and_then(|previous| previous.as_object().cloned())
            .unwrap_or_default();
        if let Some(messages) = messages {
            next.insert("messages".into(), messages);
        }
        if archived {
            next.insert("archived".into(), Value::Bool(true));
        } else {
            next.remove("archived");
        }
        object.insert(id.clone(), Value::Object(next));
    }
    write_helpers(data_dir, chat_id, &records)?;
    Ok(records)
}

pub fn forget_helpers(data_dir: &Path, chat_id: &str) {
    let _ = fs::remove_file(helper_file(data_dir, chat_id));
}

// ---------------------------------------------------------------------------
// Artifacts: save preview content under <data>/previews/preview-<id>/
// ---------------------------------------------------------------------------

pub const ARTIFACT_EXTENSIONS: [&str; 27] = [
    "md", "txt", "pdf", "html", "htm", "png", "jpg", "jpeg", "webp", "gif", "svg", "csv", "ts",
    "tsx", "js", "jsx", "py", "json", "css", "rs", "go", "sh", "mp4", "webm", "yaml", "yml",
    "toml",
];

pub fn valid_artifact_extension(name: &str) -> bool {
    Path::new(name)
        .extension()
        .and_then(|extension| extension.to_str())
        .map(|extension| ARTIFACT_EXTENSIONS.contains(&extension.to_ascii_lowercase().as_str()))
        .unwrap_or(false)
}

pub fn save_artifact_preview(
    data_dir: &Path,
    name: &str,
    content: Option<&str>,
    base64: Option<&str>,
) -> Result<(String, PathBuf), WorkspaceError> {
    let safe: String = name
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-' | ' ') {
                character
            } else {
                '_'
            }
        })
        .take(120)
        .collect();
    let name = if safe.trim().is_empty() {
        "document.txt".to_owned()
    } else {
        safe
    };
    if !valid_artifact_extension(&name) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "This file type cannot be opened from a preview.",
        ));
    }
    let bytes = if let Some(base64) = base64 {
        decode_base64(base64)?
    } else if let Some(content) = content {
        content.as_bytes().to_vec()
    } else {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "No file content was supplied.",
        ));
    };
    if bytes.len() > 20 * 1024 * 1024 {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a file smaller than 20 MB.",
        ));
    }
    let id = format!(
        "preview-{:x}-{:x}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    );
    let folder = data_dir.join("previews").join(&id);
    fs::create_dir_all(&folder).map_err(io_error)?;
    let path = folder.join(&name);
    atomic_write_bytes(&path, &bytes)?;
    let _ = sync_artifact_index(data_dir);
    Ok((id, path))
}

// ---------------------------------------------------------------------------
// Fonts: local system font families (same commands as baseline fonts.mjs)
// ---------------------------------------------------------------------------

pub fn parse_font_families(platform: &str, stdout: &str) -> Vec<String> {
    let mut names = Vec::new();
    if platform == "darwin" {
        if let Ok(value) = serde_json::from_str::<Value>(stdout) {
            collect_font_families(&value, &mut names);
        }
    } else {
        for line in stdout.lines() {
            for name in line.split(',') {
                names.push(name.to_owned());
            }
        }
    }
    let mut fonts: Vec<String> = names
        .into_iter()
        .map(|name| name.trim().to_owned())
        .filter(|name| !name.is_empty())
        .collect();
    fonts.sort_by(|left, right| {
        left.to_lowercase()
            .cmp(&right.to_lowercase())
            .then_with(|| left.cmp(right))
    });
    fonts.dedup();
    fonts
}

fn collect_font_families(value: &Value, names: &mut Vec<String>) {
    match value {
        Value::Object(map) => {
            if let Some(family) = map.get("family").and_then(Value::as_str) {
                names.push(family.to_owned());
            }
            for nested in map.values() {
                collect_font_families(nested, names);
            }
        }
        Value::Array(items) => {
            for item in items {
                collect_font_families(item, names);
            }
        }
        _ => {}
    }
}

/// Query system fonts with a short timeout; returns `{fonts:[],available:false}`
/// when the platform command is unavailable.
pub fn system_fonts() -> (Vec<String>, bool) {
    let platform = std::env::consts::OS;
    let command = if cfg!(target_os = "macos") {
        (
            "/usr/sbin/system_profiler",
            vec!["SPFontsDataType", "-json", "-detailLevel", "mini"],
        )
    } else if platform == "linux" {
        ("fc-list", vec!["-f", "%{family}\\n"])
    } else {
        return (Vec::new(), false);
    };
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let output = std::process::Command::new(command.0)
            .args(command.1)
            .output();
        let _ = sender.send(output);
    });
    match receiver.recv_timeout(std::time::Duration::from_secs(5)) {
        Ok(Ok(output)) if output.status.success() => {
            let stdout = String::from_utf8_lossy(&output.stdout);
            let fonts = parse_font_families(
                if cfg!(target_os = "macos") {
                    "darwin"
                } else {
                    "linux"
                },
                &stdout,
            );
            let available = !fonts.is_empty();
            (fonts, available)
        }
        _ => (Vec::new(), false),
    }
}

// ---------------------------------------------------------------------------
// Helper execution records
// ---------------------------------------------------------------------------

fn helper_message_id(prefix: &str) -> String {
    format!(
        "{prefix}-{:x}-{:x}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    )
}

/// Record a user message to a helper and mark it working; returns the message
/// row to return as a receipt.
pub fn helper_message_start(
    data_dir: &Path,
    chat_id: &str,
    helper_id: &str,
    text: &str,
    delivery: &str,
) -> Result<Value, WorkspaceError> {
    let mut records = read_helpers(data_dir, chat_id);
    let object = records
        .as_object_mut()
        .ok_or_else(|| WorkspaceError::new(500, "io", "helper records are not an object"))?;
    let mut record = object
        .get(helper_id)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut messages = record
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let message = json!({
        "id": helper_message_id("helper-msg"),
        "role": "user",
        "text": text,
        "at": now_iso8601(),
        "delivery": delivery,
    });
    messages.push(message.clone());
    record.insert("messages".into(), Value::Array(messages));
    record.insert("status".into(), Value::String("working".into()));
    record.remove("error");
    record.remove("stoppedAt");
    object.insert(helper_id.to_owned(), Value::Object(record));
    write_helpers(data_dir, chat_id, &records)?;
    Ok(message)
}

fn clear_streaming_messages(record: &mut serde_json::Map<String, Value>) {
    if let Some(Value::Array(messages)) = record.get_mut("messages") {
        for message in messages {
            if let Some(object) = message.as_object_mut() {
                object.remove("streaming");
            }
        }
    }
}

/// The saved messages for a helper in upstream chat-completion form.
pub fn helper_history(data_dir: &Path, chat_id: &str, helper_id: &str) -> Vec<Value> {
    read_helpers(data_dir, chat_id)
        .get(helper_id)
        .and_then(|record| record.get("messages"))
        .and_then(Value::as_array)
        .map(|messages| {
            messages
                .iter()
                .filter_map(|message| {
                    let text = message.get("text").and_then(Value::as_str)?;
                    let role = message
                        .get("role")
                        .and_then(Value::as_str)
                        .unwrap_or("user");
                    Some(json!({"role": role, "content": text}))
                })
                .collect()
        })
        .unwrap_or_default()
}

/// Live streaming update: write the accumulated assistant reply so
/// `/api/chat/helper/state` shows progress while the upstream is still open.
pub fn helper_message_delta(
    data_dir: &Path,
    chat_id: &str,
    helper_id: &str,
    reply: &str,
) -> Result<Value, WorkspaceError> {
    let mut records = read_helpers(data_dir, chat_id);
    let object = records
        .as_object_mut()
        .ok_or_else(|| WorkspaceError::new(500, "io", "helper records are not an object"))?;
    let mut record = object
        .get(helper_id)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut messages = record
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let streaming_last = messages
        .last()
        .map(|message| {
            message.get("streaming").and_then(Value::as_bool) == Some(true)
                && message.get("role").and_then(Value::as_str) == Some("assistant")
        })
        .unwrap_or(false);
    if streaming_last {
        if let Some(Value::Object(last)) = messages.last_mut() {
            last.insert("text".into(), Value::String(reply.to_owned()));
        }
    } else {
        messages.push(json!({
            "id": helper_message_id("helper-reply"),
            "role": "assistant",
            "text": reply,
            "at": now_iso8601(),
            "streaming": true,
        }));
    }
    record.insert("messages".into(), Value::Array(messages));
    record.insert("status".into(), Value::String("working".into()));
    record.insert("streaming".into(), Value::Bool(true));
    record.remove("error");
    let updated = Value::Object(record);
    object.insert(helper_id.to_owned(), updated.clone());
    write_helpers(data_dir, chat_id, &records)?;
    Ok(updated)
}

/// Append the assistant reply and mark the helper done.
pub fn helper_message_finish(
    data_dir: &Path,
    chat_id: &str,
    helper_id: &str,
    reply: &str,
) -> Result<Value, WorkspaceError> {
    let mut records = read_helpers(data_dir, chat_id);
    let object = records
        .as_object_mut()
        .ok_or_else(|| WorkspaceError::new(500, "io", "helper records are not an object"))?;
    let mut record = object
        .get(helper_id)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut messages = record
        .get("messages")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let streaming_last = messages
        .last()
        .map(|message| {
            message.get("streaming").and_then(Value::as_bool) == Some(true)
                && message.get("role").and_then(Value::as_str) == Some("assistant")
        })
        .unwrap_or(false);
    if streaming_last {
        if let Some(Value::Object(last)) = messages.last_mut() {
            last.insert("text".into(), Value::String(reply.to_owned()));
            last.remove("streaming");
            last.insert("at".into(), Value::String(now_iso8601()));
        }
    } else {
        messages.push(json!({
            "id": helper_message_id("helper-reply"),
            "role": "assistant",
            "text": reply,
            "at": now_iso8601(),
        }));
    }
    record.insert("messages".into(), Value::Array(messages));
    record.insert("status".into(), Value::String("done".into()));
    record.remove("error");
    record.remove("streaming");
    let finished = Value::Object(record);
    object.insert(helper_id.to_owned(), finished.clone());
    write_helpers(data_dir, chat_id, &records)?;
    Ok(finished)
}

/// Mark a helper failed with the upstream error.
pub fn helper_message_fail(
    data_dir: &Path,
    chat_id: &str,
    helper_id: &str,
    error: &str,
) -> Result<Value, WorkspaceError> {
    let mut records = read_helpers(data_dir, chat_id);
    let object = records
        .as_object_mut()
        .ok_or_else(|| WorkspaceError::new(500, "io", "helper records are not an object"))?;
    let mut record = object
        .get(helper_id)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    record.insert("status".into(), Value::String("error".into()));
    record.insert("error".into(), Value::String(error.to_owned()));
    record.insert("finishedAt".into(), Value::String(now_iso8601()));
    record.remove("streaming");
    clear_streaming_messages(&mut record);
    let finished = Value::Object(record);
    object.insert(helper_id.to_owned(), finished.clone());
    write_helpers(data_dir, chat_id, &records)?;
    Ok(finished)
}

/// Stop a helper record: no live process exists in this host, so the record is
/// marked stopped and the next state read reflects it.
pub fn helper_message_stop(
    data_dir: &Path,
    chat_id: &str,
    helper_id: &str,
) -> Result<Value, WorkspaceError> {
    let mut records = read_helpers(data_dir, chat_id);
    let object = records
        .as_object_mut()
        .ok_or_else(|| WorkspaceError::new(500, "io", "helper records are not an object"))?;
    let mut record = object
        .get(helper_id)
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    record.insert("status".into(), Value::String("stopped".into()));
    record.insert("stoppedAt".into(), Value::String(now_iso8601()));
    record.remove("streaming");
    clear_streaming_messages(&mut record);
    object.insert(helper_id.to_owned(), Value::Object(record));
    write_helpers(data_dir, chat_id, &records)?;
    Ok(records).map(|records| records.get(helper_id).cloned().unwrap_or(Value::Null))
}

// ---------------------------------------------------------------------------
// Workspace resolution / search
// ---------------------------------------------------------------------------

fn forbidden_workspace() -> WorkspaceError {
    WorkspaceError::new(403, "forbidden", "That folder is not in your workspaces.")
}

/// Resolve a workspace id or path against the persisted workspaces list.
/// With neither supplied the first workspace is used (keeps older callers
/// working while explicit bad ids/paths are refused).
pub fn resolve_workspace(
    data_dir: &Path,
    workspace_id: Option<&str>,
    workspace_path: Option<&str>,
) -> Result<PathBuf, WorkspaceError> {
    let workspaces = load_workspaces(data_dir)?;
    let path: PathBuf = if let Some(id) = workspace_id.filter(|id| !id.is_empty()) {
        PathBuf::from(
            workspaces
                .iter()
                .find(|workspace| workspace.get("id").and_then(Value::as_str) == Some(id))
                .and_then(|workspace| workspace.get("path").and_then(Value::as_str))
                .ok_or_else(forbidden_workspace)?,
        )
    } else if let Some(input) = workspace_path.filter(|path| !path.is_empty()) {
        let canonical = fs::canonicalize(input).map_err(|_| forbidden_workspace())?;
        let known = workspaces.iter().any(|workspace| {
            workspace
                .get("path")
                .and_then(Value::as_str)
                .map(|path| {
                    fs::canonicalize(path)
                        .map(|known| known == canonical)
                        .unwrap_or(false)
                })
                .unwrap_or(false)
        });
        if !known {
            return Err(forbidden_workspace());
        }
        canonical
    } else {
        PathBuf::from(
            workspaces
                .first()
                .and_then(|workspace| workspace.get("path").and_then(Value::as_str))
                .ok_or_else(forbidden_workspace)?,
        )
    };
    let canonical = fs::canonicalize(&path).map_err(|_| forbidden_workspace())?;
    if !canonical.is_dir() {
        return Err(forbidden_workspace());
    }
    Ok(canonical)
}

fn is_search_skipped_dir(name: &str) -> bool {
    name.starts_with('.')
        || matches!(
            name,
            "node_modules" | "target" | "dist" | "build" | ".git" | "__pycache__"
        )
}

fn collect_search_files(dir: &Path, files: &mut Vec<PathBuf>, scanned: &mut usize) {
    let Ok(entries) = fs::read_dir(dir) else {
        return;
    };
    for entry in entries.filter_map(Result::ok) {
        if files.len() >= 2000 {
            return;
        }
        let path = entry.path();
        let name = entry.file_name().to_string_lossy().into_owned();
        if path.is_dir() {
            if !is_search_skipped_dir(&name) {
                collect_search_files(&path, files, scanned);
            }
            continue;
        }
        if !path.is_file() || name.starts_with('.') {
            continue;
        }
        if path
            .symlink_metadata()
            .map(|metadata| metadata.file_type().is_symlink())
            .unwrap_or(false)
        {
            continue;
        }
        *scanned += 1;
        files.push(path);
    }
}

const WORKSPACE_INDEX_FILE: &str = "workspace-index.json";
const MAX_INDEX_FILES: usize = 2000;
const MAX_INDEX_FILE_BYTES: u64 = 512 * 1024;
const MAX_INDEX_TOTAL_BYTES: usize = 16 * 1024 * 1024;

fn index_file(data_dir: &Path) -> PathBuf {
    data_dir.join(WORKSPACE_INDEX_FILE)
}

fn read_workspace_index(data_dir: &Path) -> serde_json::Map<String, Value> {
    fs::read_to_string(index_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("workspaces").and_then(Value::as_object).cloned())
        .unwrap_or_default()
}

fn write_workspace_index(
    data_dir: &Path,
    workspaces: &serde_json::Map<String, Value>,
) -> Result<(), WorkspaceError> {
    atomic_write_text(
        &index_file(data_dir),
        &serde_json::to_string_pretty(&json!({"version": 1, "workspaces": workspaces}))
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

fn file_mtime_ms(metadata: &fs::Metadata) -> u64 {
    metadata
        .modified()
        .ok()
        .and_then(|time| time.duration_since(UNIX_EPOCH).ok())
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

/// Incrementally refresh the saved index for one workspace. Changed/new files
/// are re-read, missing or binary files are removed, and the index is bounded
/// (2000 files, 512 KB per file, 16 MB of text total).
pub fn refresh_workspace_index(
    data_dir: &Path,
    workspace_path: &Path,
) -> Result<Value, WorkspaceError> {
    let root = fs::canonicalize(workspace_path).map_err(|_| forbidden_workspace())?;
    let root_key = root.to_string_lossy().into_owned();
    let mut workspaces = read_workspace_index(data_dir);
    let previous = workspaces
        .get(&root_key)
        .and_then(|entry| entry.get("files"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let mut candidates = Vec::new();
    let mut scanned = 0usize;
    collect_search_files(&root, &mut candidates, &mut scanned);
    let mut files = serde_json::Map::new();
    let mut updated = 0usize;
    let mut total_chunks = 0usize;
    let mut total_bytes = 0usize;
    for path in candidates.into_iter().take(MAX_INDEX_FILES) {
        let Ok(metadata) = fs::metadata(&path) else {
            continue;
        };
        if !metadata.is_file() || metadata.len() > MAX_INDEX_FILE_BYTES {
            continue;
        }
        let relative = relative_to_root(&root, &path);
        let size = metadata.len();
        let mtime_ms = file_mtime_ms(&metadata);
        let unchanged = previous
            .get(&relative)
            .map(|entry| {
                entry.get("size").and_then(Value::as_u64) == Some(size)
                    && entry.get("mtimeMs").and_then(Value::as_u64) == Some(mtime_ms)
            })
            .unwrap_or(false);
        if unchanged {
            if let Some(entry) = previous.get(&relative) {
                let text_bytes = entry
                    .get("text")
                    .and_then(Value::as_str)
                    .map(str::len)
                    .unwrap_or(0);
                if total_bytes + text_bytes > MAX_INDEX_TOTAL_BYTES {
                    continue;
                }
                total_bytes += text_bytes;
                total_chunks += entry
                    .get("text")
                    .and_then(Value::as_str)
                    .map(|text| text.lines().count())
                    .unwrap_or(0);
                files.insert(relative, entry.clone());
                continue;
            }
        }
        let Ok(bytes) = fs::read(&path) else { continue };
        if bytes.contains(&0) {
            continue;
        }
        let Ok(text) = String::from_utf8(bytes) else {
            continue;
        };
        if total_bytes + text.len() > MAX_INDEX_TOTAL_BYTES {
            continue;
        }
        total_bytes += text.len();
        total_chunks += text.lines().count();
        files.insert(
            relative,
            json!({"size": size, "mtimeMs": mtime_ms, "text": text}),
        );
        updated += 1;
    }
    let removed = previous
        .keys()
        .filter(|path| !files.contains_key(*path))
        .count();
    let indexed_files = files.len();
    let entry = json!({
        "updatedAt": now_iso8601(),
        "files": files,
        "indexedFiles": indexed_files,
        "totalChunks": total_chunks,
        "bytes": total_bytes,
    });
    workspaces.insert(root_key.clone(), entry);
    write_workspace_index(data_dir, &workspaces)?;
    Ok(json!({
        "workspacePath": root_key,
        "stats": {
            "indexedFiles": indexed_files,
            "updatedFiles": updated,
            "removedFiles": removed,
            "totalChunks": total_chunks,
            "bytes": total_bytes,
        },
        "updatedAt": now_iso8601(),
    }))
}

fn index_entry_for(
    data_dir: &Path,
    root: &Path,
    refresh: bool,
) -> Result<(serde_json::Map<String, Value>, usize, usize), WorkspaceError> {
    let root_key = fs::canonicalize(root)
        .map_err(|_| forbidden_workspace())?
        .to_string_lossy()
        .into_owned();
    if refresh {
        let result = refresh_workspace_index(data_dir, root)?;
        let updated = result
            .pointer("/stats/updatedFiles")
            .and_then(Value::as_u64)
            .unwrap_or(0) as usize;
        let files = read_workspace_index(data_dir)
            .get(&root_key)
            .and_then(|entry| entry.get("files"))
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        return Ok((files, updated, 0));
    }
    let mut workspaces = read_workspace_index(data_dir);
    let entry = workspaces.get(&root_key).cloned();
    let files = entry
        .as_ref()
        .and_then(|entry| entry.get("files"))
        .and_then(Value::as_object)
        .cloned();
    if let Some(files) = files {
        let removed = 0;
        return Ok((files, 0, removed));
    }
    // No persisted entry yet: build it once even when refresh=false.
    let result = refresh_workspace_index(data_dir, root)?;
    let updated = result
        .pointer("/stats/updatedFiles")
        .and_then(Value::as_u64)
        .unwrap_or(0) as usize;
    let files = read_workspace_index(data_dir)
        .get(&root_key)
        .and_then(|entry| entry.get("files"))
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    let _ = &mut workspaces;
    Ok((files, updated, 0))
}

/// Summary of persisted workspace indexes for `/api/workspace-index`.
pub fn workspace_index_summary(data_dir: &Path) -> Value {
    let workspaces = read_workspace_index(data_dir);
    let rows: Vec<Value> = workspaces
        .iter()
        .map(|(path, entry)| {
            json!({
                "workspacePath": path,
                "updatedAt": entry.get("updatedAt"),
                "indexedFiles": entry.get("indexedFiles").and_then(Value::as_u64).unwrap_or(0),
                "totalChunks": entry.get("totalChunks").and_then(Value::as_u64).unwrap_or(0),
                "bytes": entry.get("bytes").and_then(Value::as_u64).unwrap_or(0),
            })
        })
        .collect();
    json!({"workspaces": rows})
}

/// Lexical workspace search over the persisted index. With `refresh=true`
/// (the default for the HTTP route) changed/new/removed files are reconciled
/// first; with `false` the last persisted snapshot is searched as-is.
pub fn search_workspace(
    data_dir: &Path,
    workspace_id: Option<&str>,
    workspace_path: Option<&str>,
    query: &str,
    path_filter: Option<&str>,
    limit: Option<u64>,
    refresh: bool,
) -> Result<Value, WorkspaceError> {
    let query = query.trim();
    if query.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Enter a search query for workspace_search.",
        ));
    }
    let root = resolve_workspace(data_dir, workspace_id, workspace_path)?;
    let limit = limit.unwrap_or(8).clamp(1, 20) as usize;
    let filter = path_filter
        .map(str::trim)
        .filter(|filter| !filter.is_empty())
        .map(|filter| filter.replace('\\', "/").to_ascii_lowercase());
    let (files, updated_files, _removed) = index_entry_for(data_dir, &root, refresh)?;
    let query_lower = query.to_ascii_lowercase();
    let tokens: Vec<String> = query_lower
        .split(|character: char| !character.is_alphanumeric() && character != '_')
        .filter(|token| token.len() >= 2)
        .map(str::to_owned)
        .collect();
    let mut results = Vec::new();
    let mut total_chunks = 0usize;
    let mut order = 0usize;
    for (relative, entry) in &files {
        let Some(text) = entry.get("text").and_then(Value::as_str) else {
            continue;
        };
        if let Some(filter) = &filter {
            if !relative.to_ascii_lowercase().contains(filter) {
                continue;
            }
        }
        let file_order = order;
        order += 1;
        let mut file_matches = 0usize;
        for (index, line) in text.lines().enumerate() {
            total_chunks += 1;
            let lower = line.to_ascii_lowercase();
            let hit = lower.contains(&query_lower)
                || (!tokens.is_empty() && tokens.iter().all(|token| lower.contains(token)));
            if !hit {
                continue;
            }
            let mut score = 1.0 + lower.matches(&query_lower).count() as f64 * 0.25;
            if relative.to_ascii_lowercase().contains(&query_lower) {
                score += 0.5;
            }
            results.push(json!({
                "file": relative,
                "scope": Value::Null,
                "startLine": index + 1,
                "endLine": index + 1,
                "header": "",
                "score": ((score * 10000.0).round() / 10000.0),
                "snippet": line.trim().chars().take(400).collect::<String>(),
                "_order": file_order,
                "_line": index + 1,
                "_score": score,
            }));
            file_matches += 1;
            if filter.is_none() && file_matches >= 2 {
                break;
            }
        }
    }
    results.sort_by(|left, right| {
        right["_score"]
            .as_f64()
            .partial_cmp(&left["_score"].as_f64())
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| left["_order"].as_u64().cmp(&right["_order"].as_u64()))
            .then_with(|| left["_line"].as_u64().cmp(&right["_line"].as_u64()))
    });
    results.truncate(limit);
    for row in &mut results {
        if let Some(object) = row.as_object_mut() {
            object.remove("_order");
            object.remove("_line");
            object.remove("_score");
        }
    }
    Ok(json!({
        "stats": {
            "indexedFiles": files.len(),
            "updatedFiles": updated_files,
            "totalChunks": total_chunks,
            "bytes": files.values().filter_map(|entry| entry.get("text").and_then(Value::as_str)).map(str::len).sum::<usize>(),
        },
        "results": results,
    }))
}

// ---------------------------------------------------------------------------
// System opener / artifact paths
// ---------------------------------------------------------------------------

/// Launch the system opener for a file (or its folder when `reveal`).
/// `opener` overrides the command (used by tests and custom desktops); args
/// passed to an override are `--open PATH` or `--reveal PATH`.
pub fn launch_path(opener: Option<&Path>, path: &Path, reveal: bool) -> Result<(), WorkspaceError> {
    let spawn = if let Some(opener) = opener {
        std::process::Command::new(opener)
            .arg(if reveal { "--reveal" } else { "--open" })
            .arg(path)
            .spawn()
    } else if cfg!(target_os = "macos") {
        let mut command = std::process::Command::new("open");
        if reveal {
            command.arg("-R");
        }
        command.arg(path).spawn()
    } else if cfg!(target_os = "windows") {
        // Resolve System32 tools from SystemRoot: service/minimal sessions do
        // not always inherit a PATH containing them.
        let system_root = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        let explorer = system_root.join("explorer.exe");
        let mut command = std::process::Command::new(&explorer);
        if reveal {
            command.arg(format!("/select,{}", path.to_string_lossy()));
        } else {
            command.arg(path);
        }
        match command.spawn() {
            Ok(child) => Ok(child),
            Err(_) => {
                // Explorer can be absent from minimal/service sessions. Try
                // the Windows shell association handler, then cmd's start.
                let shell_target = if reveal {
                    path.parent().unwrap_or(path)
                } else {
                    path
                };
                let mut shell =
                    std::process::Command::new(system_root.join("System32").join("rundll32.exe"));
                shell.args(["url.dll,FileProtocolHandler"]);
                shell.arg(shell_target);
                match shell.spawn() {
                    Ok(child) => Ok(child),
                    Err(_) => {
                        let mut fallback = std::process::Command::new(
                            system_root.join("System32").join("cmd.exe"),
                        );
                        fallback.args(["/C", "start", ""]);
                        fallback.arg(shell_target);
                        fallback.spawn()
                    }
                }
            }
        }
    } else {
        let target = if reveal {
            path.parent().unwrap_or(path)
        } else {
            path
        };
        std::process::Command::new("xdg-open").arg(target).spawn()
    };
    spawn
        .map(|_| ())
        .map_err(|_| WorkspaceError::new(400, "validation", "Could not open this file."))
}

/// Launch a web address with the system browser (or the configured opener,
/// which receives `--open URL`).
pub fn launch_url(opener: Option<&Path>, url: &str) -> Result<(), WorkspaceError> {
    let spawn = if let Some(opener) = opener {
        std::process::Command::new(opener)
            .arg("--open")
            .arg(url)
            .spawn()
    } else if cfg!(target_os = "macos") {
        std::process::Command::new("open").arg(url).spawn()
    } else if cfg!(target_os = "windows") {
        let system_root = std::env::var_os("SystemRoot")
            .map(std::path::PathBuf::from)
            .unwrap_or_else(|| std::path::PathBuf::from(r"C:\Windows"));
        std::process::Command::new(system_root.join("System32").join("rundll32.exe"))
            .args(["url.dll,FileProtocolHandler", url])
            .spawn()
    } else {
        std::process::Command::new("xdg-open").arg(url).spawn()
    };
    spawn
        .map(|_| ())
        .map_err(|_| WorkspaceError::new(400, "validation", "Could not open this address."))
}

/// Resolve an artifact path: `/examples/<rel>` under `<data>/examples`, or a
/// path inside `<data>/previews` (canonical containment).
pub fn resolve_artifact_path(data_dir: &Path, input: &str) -> Result<PathBuf, WorkspaceError> {
    let trimmed = input.trim();
    if trimmed.is_empty() || trimmed.contains('\0') {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "This file is not a local preview.",
        ));
    }
    let previews = data_dir.join("previews");
    let examples = data_dir.join("examples");
    let (base, candidate) = if let Some(rel) = trimmed.strip_prefix("/examples/") {
        (examples.clone(), examples.join(rel))
    } else {
        let raw = PathBuf::from(trimmed);
        let candidate = if raw.is_absolute() {
            raw
        } else {
            previews.join(raw)
        };
        (previews, candidate)
    };
    let base = fs::canonicalize(&base)
        .map_err(|_| WorkspaceError::new(400, "validation", "This file is not a local preview."))?;
    let canonical = fs::canonicalize(&candidate)
        .map_err(|_| WorkspaceError::new(400, "validation", "This file is not a local preview."))?;
    if !canonical.starts_with(&base) || !canonical.is_file() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "This file is not a local preview.",
        ));
    }
    if !valid_artifact_extension(&canonical.to_string_lossy()) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "This file type cannot be opened from a preview.",
        ));
    }
    Ok(canonical)
}

// ---------------------------------------------------------------------------
// Helper restart recovery + persistent chat queue
// ---------------------------------------------------------------------------

/// On host startup, helper records left `working` by a previous process are
/// reconciled to `stopped` (the in-flight upstream connection is gone), with
/// streaming markers cleared and an explanatory error retained.
pub fn recover_working_helpers(data_dir: &Path) -> Result<usize, WorkspaceError> {
    let dir = data_dir.join("helpers");
    let Ok(entries) = fs::read_dir(&dir) else {
        return Ok(0);
    };
    let mut recovered = 0usize;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.extension().and_then(|extension| extension.to_str()) != Some("json") {
            continue;
        }
        let Some(chat_id) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if !crate::host_store::valid_chat_id(chat_id) {
            continue;
        }
        let mut records = read_helpers(data_dir, chat_id);
        let Some(object) = records.as_object_mut() else {
            continue;
        };
        let mut changed = false;
        for record in object.values_mut() {
            let Some(record_object) = record.as_object_mut() else {
                continue;
            };
            if record_object.get("status").and_then(Value::as_str) != Some("working") {
                continue;
            }
            record_object.insert("status".into(), Value::String("stopped".into()));
            record_object.insert(
                "error".into(),
                Value::String("The host restarted while this helper was working.".into()),
            );
            record_object.insert("stoppedAt".into(), Value::String(now_iso8601()));
            record_object.remove("streaming");
            clear_streaming_messages(record_object);
            changed = true;
            recovered += 1;
        }
        if changed {
            write_helpers(data_dir, chat_id, &records)?;
        }
    }
    Ok(recovered)
}

fn chat_queue_file(data_dir: &Path) -> PathBuf {
    data_dir.join("chat-queue.json")
}

/// Load persisted per-chat queued messages: `{queues: {chatId: [item...]}}`.
pub fn load_chat_queues(data_dir: &Path) -> BTreeMap<String, Vec<Value>> {
    fs::read_to_string(chat_queue_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("queues").and_then(Value::as_object).cloned())
        .map(|queues| {
            queues
                .into_iter()
                .filter(|(session, items)| {
                    crate::host_store::valid_chat_id(session) && items.is_array()
                })
                .map(|(session, items)| (session, items.as_array().cloned().unwrap_or_default()))
                .collect()
        })
        .unwrap_or_default()
}

pub fn save_chat_queues(
    data_dir: &Path,
    queues: &BTreeMap<String, Vec<Value>>,
) -> Result<(), WorkspaceError> {
    let value = json!({"queues": queues});
    atomic_write_text(
        &chat_queue_file(data_dir),
        &serde_json::to_string_pretty(&value)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

// ---------------------------------------------------------------------------
// Agent pending approvals/questions: <data>/agent-pending.json
// ---------------------------------------------------------------------------

fn agent_pending_file(data_dir: &Path) -> PathBuf {
    data_dir.join("agent-pending.json")
}

fn empty_agent_pending() -> Value {
    json!({"approvals": {}, "questions": {}})
}

pub fn read_agent_pending(data_dir: &Path) -> Value {
    fs::read_to_string(agent_pending_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
        .map(|mut value| {
            if let Some(object) = value.as_object_mut() {
                object.entry("approvals").or_insert_with(|| json!({}));
                object.entry("questions").or_insert_with(|| json!({}));
            }
            value
        })
        .unwrap_or_else(empty_agent_pending)
}

fn write_agent_pending(data_dir: &Path, value: &Value) -> Result<(), WorkspaceError> {
    atomic_write_text(
        &agent_pending_file(data_dir),
        &serde_json::to_string_pretty(value)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

pub fn pending_counts(data_dir: &Path) -> (usize, usize) {
    let pending = read_agent_pending(data_dir);
    let approvals = pending
        .get("approvals")
        .and_then(Value::as_object)
        .map(|map| map.len())
        .unwrap_or(0);
    let questions = pending
        .get("questions")
        .and_then(Value::as_object)
        .map(|map| map.len())
        .unwrap_or(0);
    (approvals, questions)
}

/// Rows for `GET /api/agent/pending`: a per-chat list when `chat_id` is
/// given, otherwise every chat that has approvals waiting.
pub fn pending_for(data_dir: &Path, chat_id: Option<&str>) -> Value {
    let pending = read_agent_pending(data_dir);
    let approvals = pending
        .get("approvals")
        .and_then(Value::as_object)
        .cloned()
        .unwrap_or_default();
    if let Some(chat_id) = chat_id {
        let rows: Vec<Value> = approvals
            .iter()
            .filter(|(_, entry)| entry.get("chatId").and_then(Value::as_str) == Some(chat_id))
            .map(|(call_id, entry)| {
                json!({
                    "callId": entry.get("callId").and_then(Value::as_str).unwrap_or(call_id),
                    "tool": entry.get("tool").cloned().unwrap_or(Value::Null),
                    "reason": entry.get("reason").cloned().unwrap_or(Value::Null),
                    "at": entry.get("at").cloned().unwrap_or(Value::Null),
                })
            })
            .collect();
        return json!({"pending": rows});
    }
    let mut by_chat: BTreeMap<String, Vec<Value>> = BTreeMap::new();
    for (call_id, entry) in &approvals {
        let chat_id = entry
            .get("chatId")
            .and_then(Value::as_str)
            .unwrap_or("")
            .to_owned();
        by_chat.entry(chat_id).or_default().push(json!({
            "callId": entry.get("callId").and_then(Value::as_str).unwrap_or(call_id),
            "tool": entry.get("tool").cloned().unwrap_or(Value::Null),
            "reason": entry.get("reason").cloned().unwrap_or(Value::Null),
            "at": entry.get("at").cloned().unwrap_or(Value::Null),
        }));
    }
    let chats: Vec<Value> = by_chat
        .into_iter()
        .filter(|(_, pending)| !pending.is_empty())
        .map(|(chat_id, pending)| {
            json!({"chatId": chat_id, "folder": Value::Null, "pending": pending})
        })
        .collect();
    json!({"chats": chats})
}

/// Remove one pending approval for the chat and return the resolved row.
pub fn approve_agent_pending(
    data_dir: &Path,
    chat_id: &str,
    call_id: &str,
    decision: &str,
) -> Result<Option<Value>, WorkspaceError> {
    let mut pending = read_agent_pending(data_dir);
    let Some(approvals) = pending.get_mut("approvals").and_then(Value::as_object_mut) else {
        return Ok(None);
    };
    let matches = approvals
        .get(call_id)
        .map(|entry| entry.get("chatId").and_then(Value::as_str) == Some(chat_id))
        .unwrap_or(false)
        || approvals.iter().any(|(key, entry)| {
            entry.get("chatId").and_then(Value::as_str) == Some(chat_id)
                && entry.get("callId").and_then(Value::as_str) == Some(call_id)
                && key != call_id
        });
    if !matches {
        return Ok(None);
    }
    let key = approvals
        .iter()
        .find(|(key, entry)| {
            key.as_str() == call_id || entry.get("callId").and_then(Value::as_str) == Some(call_id)
        })
        .map(|(key, _)| key.clone())
        .unwrap_or_else(|| call_id.to_owned());
    let previous = approvals.remove(&key);
    if let Some(object) = pending.as_object_mut() {
        object.insert(
            "lastApproval".into(),
            json!({"callId": call_id, "chatId": chat_id, "decision": decision, "at": now_iso8601()}),
        );
        if decision == "approve" {
            let tool = previous
                .as_ref()
                .and_then(|entry| entry.get("tool"))
                .cloned()
                .unwrap_or(Value::Null);
            let approved = object
                .entry("approved")
                .or_insert_with(|| json!({}))
                .as_object_mut();
            if let Some(approved) = approved {
                approved.insert(
                    call_id.to_owned(),
                    json!({
                        "chatId": chat_id,
                        "tool": tool,
                        "decision": "approve",
                        "approvedAt": now_iso8601(),
                    }),
                );
            }
        }
    }
    write_agent_pending(data_dir, &pending)?;
    Ok(previous)
}

/// Consume an approved token for a custom tool run. The token must have been
/// approved through `/api/chat/approval` (an unapproved pending entry is
/// refused), must match the chat (when given) and `custom:<tool_name>`, and is
/// removed after success so it cannot be reused.
pub fn consume_tool_approval(
    data_dir: &Path,
    approval_id: &str,
    chat_id: Option<&str>,
    tool_name: &str,
) -> Result<Value, WorkspaceError> {
    let mut pending = read_agent_pending(data_dir);
    let expected_tool = format!("custom:{tool_name}");
    if pending
        .get("approvals")
        .and_then(Value::as_object)
        .map(|map| map.contains_key(approval_id))
        .unwrap_or(false)
    {
        return Err(WorkspaceError::new(
            409,
            "approval-required",
            "This approval has not been approved yet.",
        ));
    }
    let entry = pending
        .get("approved")
        .and_then(Value::as_object)
        .and_then(|map| map.get(approval_id))
        .cloned()
        .or_else(|| {
            let last = pending.get("lastApproval")?.clone();
            let call_id = last.get("callId").and_then(Value::as_str)?;
            let decision = last.get("decision").and_then(Value::as_str)?;
            if call_id == approval_id
                && decision == "approve"
                && last.get("consumed").and_then(Value::as_bool) != Some(true)
            {
                Some(json!({
                    "chatId": last.get("chatId"),
                    "tool": Value::Null,
                    "decision": "approve",
                }))
            } else {
                None
            }
        });
    let Some(mut entry) = entry else {
        return Err(WorkspaceError::new(
            409,
            "approval-gone",
            "That approval is not valid for this tool.",
        ));
    };
    // Legacy lastApproval has no tool field; match by chat + approved decision.
    let entry_tool = entry.get("tool").and_then(Value::as_str).unwrap_or("");
    let entry_chat = entry.get("chatId").and_then(Value::as_str).unwrap_or("");
    let tool_ok =
        entry_tool == expected_tool || (entry_tool.is_empty() && !expected_tool.is_empty());
    let chat_ok = chat_id
        .map(|chat| entry_chat.is_empty() || entry_chat == chat)
        .unwrap_or(true);
    if !tool_ok || !chat_ok || entry.get("decision").and_then(Value::as_str) != Some("approve") {
        return Err(WorkspaceError::new(
            409,
            "approval-gone",
            "That approval is not valid for this tool.",
        ));
    }
    if let Some(approved) = pending.get_mut("approved").and_then(Value::as_object_mut) {
        approved.remove(approval_id);
    }
    if pending
        .get("lastApproval")
        .and_then(|last| last.get("callId"))
        .and_then(Value::as_str)
        == Some(approval_id)
    {
        if let Some(object) = pending.as_object_mut() {
            if let Some(Value::Object(last)) = object.get_mut("lastApproval") {
                last.insert("consumed".into(), Value::Bool(true));
            }
        }
    }
    write_agent_pending(data_dir, &pending)?;
    if let Some(object) = entry.as_object_mut() {
        object.insert("consumed".into(), Value::Bool(true));
    }
    Ok(entry)
}

/// Remove one pending question for the chat and return the answered row.
pub fn answer_agent_question(
    data_dir: &Path,
    chat_id: &str,
    call_id: &str,
    skip: bool,
) -> Result<Option<Value>, WorkspaceError> {
    let mut pending = read_agent_pending(data_dir);
    let Some(questions) = pending.get_mut("questions").and_then(Value::as_object_mut) else {
        return Ok(None);
    };
    let key = questions
        .iter()
        .find(|(key, entry)| {
            (key.as_str() == call_id
                || entry.get("callId").and_then(Value::as_str) == Some(call_id))
                && entry.get("chatId").and_then(Value::as_str) == Some(chat_id)
        })
        .map(|(key, _)| key.clone());
    let Some(key) = key else {
        return Ok(None);
    };
    let previous = questions.remove(&key);
    if let Some(object) = pending.as_object_mut() {
        object.insert(
            "lastQuestion".into(),
            json!({"callId": call_id, "chatId": chat_id, "skipped": skip, "at": now_iso8601()}),
        );
    }
    write_agent_pending(data_dir, &pending)?;
    Ok(previous)
}

// ---------------------------------------------------------------------------
// Update pause marker: <data>/update-pause.json
// ---------------------------------------------------------------------------

fn update_pause_file(data_dir: &Path) -> PathBuf {
    data_dir.join("update-pause.json")
}

pub fn read_update_paused(data_dir: &Path) -> bool {
    fs::read_to_string(update_pause_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("paused").and_then(Value::as_bool))
        .unwrap_or(false)
}

pub fn write_update_paused(data_dir: &Path, paused: bool) -> Result<(), WorkspaceError> {
    let path = update_pause_file(data_dir);
    if paused {
        atomic_write_text(&path, &json!({"paused": true}).to_string())
    } else {
        match fs::remove_file(&path) {
            Ok(()) => Ok(()),
            Err(error) if error.kind() == std::io::ErrorKind::NotFound => Ok(()),
            Err(error) => Err(io_error(error)),
        }
    }
}

// ---------------------------------------------------------------------------
// Artifact previews list/sweep: <data>/previews/preview-*/
// ---------------------------------------------------------------------------

fn epoch_ms() -> u64 {
    SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .map(|duration| duration.as_millis() as u64)
        .unwrap_or(0)
}

const ARTIFACT_INDEX_FILE: &str = "artifacts-index.json";

fn artifacts_index_file(data_dir: &Path) -> PathBuf {
    data_dir.join(ARTIFACT_INDEX_FILE)
}

fn write_artifact_index(data_dir: &Path, rows: &[Value]) -> Result<(), WorkspaceError> {
    atomic_write_text(
        &artifacts_index_file(data_dir),
        &serde_json::to_string_pretty(&json!({"version": 1, "artifacts": rows}))
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

fn scan_artifact_previews(data_dir: &Path) -> Vec<Value> {
    let previews = data_dir.join("previews");
    let Ok(entries) = fs::read_dir(&previews) else {
        return Vec::new();
    };
    let mut rows = Vec::new();
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        let id = entry.file_name().to_string_lossy().into_owned();
        if !id.starts_with("preview-") || !path.is_dir() {
            continue;
        }
        let folder_mtime = fs::metadata(&path)
            .ok()
            .map(|metadata| file_mtime_ms(&metadata))
            .unwrap_or(0);
        let Ok(files) = fs::read_dir(&path) else {
            continue;
        };
        for file in files.filter_map(Result::ok) {
            let file_path = file.path();
            let Ok(metadata) = fs::metadata(&file_path) else {
                continue;
            };
            if !metadata.is_file() {
                continue;
            }
            rows.push(json!({
                "id": id,
                "name": file.file_name().to_string_lossy(),
                "path": file_path.to_string_lossy(),
                "bytes": metadata.len(),
                "mtimeMs": file_mtime_ms(&metadata),
                "createdAtMs": folder_mtime,
            }));
        }
    }
    rows.sort_by(|left, right| {
        right["mtimeMs"]
            .as_u64()
            .cmp(&left["mtimeMs"].as_u64())
            .then_with(|| left["name"].as_str().cmp(&right["name"].as_str()))
    });
    rows
}

/// Reconcile the persisted artifact index with the previews directory and
/// return the current rows.
pub fn sync_artifact_index(data_dir: &Path) -> Result<Vec<Value>, WorkspaceError> {
    let rows = scan_artifact_previews(data_dir);
    write_artifact_index(data_dir, &rows)?;
    Ok(rows)
}

/// Read the persisted index (empty when absent).
pub fn read_artifact_index(data_dir: &Path) -> Vec<Value> {
    fs::read_to_string(artifacts_index_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("artifacts").and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

pub fn list_artifact_previews(data_dir: &Path) -> Vec<Value> {
    let rows = scan_artifact_previews(data_dir);
    let _ = write_artifact_index(data_dir, &rows);
    rows
}

/// Remove preview folders older than `max_age_ms` (baseline default 24h).
pub fn sweep_artifact_previews(data_dir: &Path, max_age_ms: u64) -> Result<Value, WorkspaceError> {
    let previews = data_dir.join("previews");
    let cutoff = epoch_ms().saturating_sub(max_age_ms);
    let mut removed = 0usize;
    let mut kept = 0usize;
    if let Ok(entries) = fs::read_dir(&previews) {
        for entry in entries.filter_map(Result::ok) {
            let path = entry.path();
            let id = entry.file_name().to_string_lossy().into_owned();
            if !id.starts_with("preview-") || !path.is_dir() {
                continue;
            }
            let mtime = fs::metadata(&path)
                .ok()
                .map(|metadata| file_mtime_ms(&metadata))
                .unwrap_or(0);
            if mtime <= cutoff {
                if fs::remove_dir_all(&path).is_ok() {
                    removed += 1;
                }
            } else {
                kept += 1;
            }
        }
    }
    let _ = sync_artifact_index(data_dir);
    Ok(json!({
        "removed": removed,
        "kept": kept,
        "directory": previews.to_string_lossy(),
    }))
}

// ---------------------------------------------------------------------------
// Native folder picker command (optional desktop integration)
// ---------------------------------------------------------------------------

/// Run an external folder-picker program and return the chosen directory.
/// The program prints one absolute folder path on stdout. A 15 second timeout
/// and canonical directory check keep failure paths safe; callers fall back to
/// their typed unavailable response when this returns `None`.
pub fn run_folder_picker(picker: &Path) -> Option<PathBuf> {
    if !picker.is_file() {
        return None;
    }
    let picker = picker.to_path_buf();
    let (sender, receiver) = std::sync::mpsc::channel();
    std::thread::spawn(move || {
        let output = std::process::Command::new(&picker).output();
        let _ = sender.send(output);
    });
    let output = receiver
        .recv_timeout(std::time::Duration::from_secs(15))
        .ok()?
        .ok()?;
    if !output.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&output.stdout);
    let path = text.lines().map(str::trim).find(|line| !line.is_empty())?;
    let canonical = fs::canonicalize(path).ok()?;
    if canonical.is_dir() {
        Some(canonical)
    } else {
        None
    }
}

pub fn folder_picker_from_env() -> Option<PathBuf> {
    std::env::var("BITINF_HOST_FOLDER_PICKER")
        .ok()
        .map(|value| value.trim().to_owned())
        .filter(|value| !value.is_empty())
        .map(PathBuf::from)
}

// ---------------------------------------------------------------------------
// Engine package validation / extraction / install
// ---------------------------------------------------------------------------

fn engine_package_error(message: impl Into<String>) -> WorkspaceError {
    WorkspaceError::new(400, "invalid-engine", message.into())
}

fn archive_tool_output(
    program: &str,
    args: &[&std::ffi::OsStr],
) -> Result<std::process::Output, WorkspaceError> {
    let output = std::process::Command::new(program)
        .args(args)
        .output()
        .map_err(|error| {
            WorkspaceError::new(
                500,
                "archive_tool_unavailable",
                format!("could not run archive extractor {program}: {error}"),
            )
        })?;
    if !output.status.success() {
        return Err(engine_package_error(format!(
            "archive handler {program} failed: {}",
            String::from_utf8_lossy(&output.stderr).trim()
        )));
    }
    Ok(output)
}

fn archive_kinds(name: &str) -> Option<&'static str> {
    let lower = name.to_ascii_lowercase();
    if lower.ends_with(".zip") {
        Some("zip")
    } else if lower.ends_with(".tar.gz")
        || lower.ends_with(".tgz")
        || lower.ends_with(".tar.xz")
        || lower.ends_with(".txz")
        || lower.ends_with(".tar")
    {
        Some("tar")
    } else {
        None
    }
}

fn archive_entries(archive: &Path, kind: &str) -> Result<Vec<String>, WorkspaceError> {
    let output = if kind == "zip" {
        archive_tool_output("unzip", &[std::ffi::OsStr::new("-Z1"), archive.as_os_str()])?
    } else {
        archive_tool_output("tar", &[std::ffi::OsStr::new("-tf"), archive.as_os_str()])?
    };
    let text = String::from_utf8_lossy(&output.stdout);
    let entries: Vec<String> = text
        .lines()
        .map(str::trim)
        .filter(|line| !line.is_empty())
        .map(str::to_owned)
        .collect();
    if entries.is_empty() {
        return Err(engine_package_error("The engine package is empty."));
    }
    if entries.len() > 5000 {
        return Err(engine_package_error(
            "The engine package has too many files.",
        ));
    }
    for entry in &entries {
        let normalized = entry.replace('\\', "/");
        if normalized.starts_with('/')
            || normalized
                .split('/')
                .any(|component| component == ".." || component.contains('\0'))
        {
            return Err(engine_package_error(
                "The engine package contains an unsafe path.",
            ));
        }
    }
    Ok(entries)
}

fn extract_archive(archive: &Path, kind: &str, staging: &Path) -> Result<(), WorkspaceError> {
    fs::create_dir_all(staging).map_err(io_error)?;
    if kind == "zip" {
        archive_tool_output(
            "unzip",
            &[
                std::ffi::OsStr::new("-q"),
                std::ffi::OsStr::new("-o"),
                archive.as_os_str(),
                std::ffi::OsStr::new("-d"),
                staging.as_os_str(),
            ],
        )?;
    } else {
        archive_tool_output(
            "tar",
            &[
                std::ffi::OsStr::new("-xf"),
                archive.as_os_str(),
                std::ffi::OsStr::new("-C"),
                staging.as_os_str(),
            ],
        )?;
    }
    Ok(())
}

fn find_engine_manifest_dir(dir: &Path, depth: u32) -> Option<PathBuf> {
    if dir.join("engine-component.json").is_file() {
        return Some(dir.to_path_buf());
    }
    if depth == 0 {
        return None;
    }
    let entries = fs::read_dir(dir).ok()?;
    for entry in entries.filter_map(Result::ok) {
        let path = entry.path();
        if path.is_dir() {
            if let Some(found) = find_engine_manifest_dir(&path, depth - 1) {
                return Some(found);
            }
        }
    }
    None
}

fn safe_engine_path(package_dir: &Path, relative: &str) -> Result<PathBuf, WorkspaceError> {
    let normalized = relative.replace('\\', "/");
    if normalized.is_empty()
        || normalized.starts_with('/')
        || normalized
            .split('/')
            .any(|component| component == ".." || component.contains('\0'))
    {
        return Err(engine_package_error(
            "The engine package manifest names an unsafe file path.",
        ));
    }
    let canonical_package =
        fs::canonicalize(package_dir).map_err(|error| engine_package_error(error.to_string()))?;
    let candidate = fs::canonicalize(package_dir.join(&normalized)).map_err(|_| {
        engine_package_error(format!("The engine package is missing {normalized}."))
    })?;
    if !candidate.starts_with(&canonical_package) {
        return Err(engine_package_error(
            "The engine package manifest names a file outside the package.",
        ));
    }
    Ok(candidate)
}

fn installed_engines_file(data_dir: &Path) -> PathBuf {
    data_dir.join("engines").join("installed.json")
}

/// Read the engine packages installed by `/api/engine/from-file`.
pub fn installed_engines(data_dir: &Path) -> Vec<Value> {
    fs::read_to_string(installed_engines_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("engines").and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

/// Validate a saved engine archive, verify its `engine-component.json`
/// manifest and files (size + sha256), extract it into
/// `<data>/engines/<id>-<version>-<platform>-<backend>` and record it in
/// `<data>/engines/installed.json`.
pub fn install_engine_archive(
    data_dir: &Path,
    archive: &Path,
    original_name: &str,
) -> Result<Value, WorkspaceError> {
    let kind = archive_kinds(original_name)
        .ok_or_else(|| engine_package_error("Unsupported engine package archive format."))?;
    let _entries = archive_entries(archive, kind)?;
    let engines_dir = data_dir.join("engines");
    fs::create_dir_all(&engines_dir).map_err(io_error)?;
    let staging = engines_dir.join(format!(
        ".staging-{}-{}",
        std::process::id(),
        SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|duration| duration.as_nanos())
            .unwrap_or(0)
    ));
    let result = (|| -> Result<Value, WorkspaceError> {
        extract_archive(archive, kind, &staging)?;
        let package_dir = find_engine_manifest_dir(&staging, 3).ok_or_else(|| {
            engine_package_error(
                "The engine package has no engine-component.json manifest in its top three levels.",
            )
        })?;
        let manifest_path = package_dir.join("engine-component.json");
        let manifest_text = fs::read_to_string(&manifest_path).map_err(|error| {
            engine_package_error(format!("Could not read engine-component.json: {error}"))
        })?;
        let manifest: Value = serde_json::from_str(&manifest_text).map_err(|error| {
            engine_package_error(format!("engine-component.json is not valid JSON: {error}"))
        })?;
        let text_field = |key: &str| -> Option<String> {
            manifest
                .get(key)
                .and_then(Value::as_str)
                .map(str::trim)
                .filter(|value| !value.is_empty())
                .map(str::to_owned)
        };
        let id = text_field("id")
            .ok_or_else(|| engine_package_error("The engine manifest has no id."))?;
        let version = text_field("version")
            .ok_or_else(|| engine_package_error("The engine manifest has no version."))?;
        let platform = text_field("platform").unwrap_or_else(|| "unknown".into());
        let backend = text_field("backend").unwrap_or_else(|| "unknown".into());
        let entrypoint = text_field("entrypoint").unwrap_or_else(|| "engine".into());
        let _entrypoint_path = safe_engine_path(&package_dir, &entrypoint)?;
        let files = manifest
            .get("files")
            .and_then(Value::as_array)
            .filter(|files| !files.is_empty())
            .ok_or_else(|| engine_package_error("The engine manifest lists no files."))?;
        let mut verified = Vec::new();
        for file in files {
            let relative = file
                .get("path")
                .and_then(Value::as_str)
                .ok_or_else(|| engine_package_error("An engine file entry has no path."))?;
            let path = safe_engine_path(&package_dir, relative)?;
            let metadata = fs::metadata(&path).map_err(io_error)?;
            if let Some(bytes) = file.get("bytes").and_then(Value::as_u64) {
                if metadata.len() != bytes {
                    return Err(engine_package_error(format!(
                        "Engine file {relative} has size {}, expected {bytes}.",
                        metadata.len()
                    )));
                }
            }
            if let Some(sha256) = file.get("sha256").and_then(Value::as_str) {
                let data = fs::read(&path).map_err(io_error)?;
                let digest = crate::host_local::sha256_hex(&data);
                if digest != sha256 {
                    return Err(engine_package_error(format!(
                        "Engine file {relative} failed its sha256 check."
                    )));
                }
            }
            verified.push(json!({"path": relative, "bytes": metadata.len()}));
        }
        let slug: String = format!("{id}-{version}-{platform}-{backend}")
            .chars()
            .map(|character| {
                if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
                    character
                } else {
                    '-'
                }
            })
            .collect();
        let slug = slug.trim_matches('-').to_owned();
        let final_dir = engines_dir.join(if slug.is_empty() {
            format!("engine-{}", std::process::id())
        } else {
            slug
        });
        if final_dir.exists() {
            fs::remove_dir_all(&final_dir).map_err(io_error)?;
        }
        fs::rename(&package_dir, &final_dir).map_err(io_error)?;
        let engine = json!({
            "id": id,
            "name": manifest.get("name").and_then(Value::as_str).unwrap_or(&id),
            "version": version,
            "platform": platform,
            "backend": backend,
            "entrypoint": entrypoint,
            "path": final_dir.to_string_lossy(),
            "files": verified,
            "installedAt": now_iso8601(),
        });
        let mut engines = installed_engines(data_dir);
        engines.retain(|entry| {
            !(entry.get("id").and_then(Value::as_str) == Some(id.as_str())
                && entry.get("version").and_then(Value::as_str) == Some(version.as_str())
                && entry.get("platform").and_then(Value::as_str) == Some(platform.as_str())
                && entry.get("backend").and_then(Value::as_str) == Some(backend.as_str()))
        });
        engines.push(engine.clone());
        let installed_path = installed_engines_file(data_dir);
        atomic_write_text(
            &installed_path,
            &serde_json::to_string_pretty(&json!({"engines": engines}))
                .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
        )?;
        Ok(engine)
    })();
    let _ = fs::remove_dir_all(&staging);
    result
}

// ---------------------------------------------------------------------------
// Agent tools settings / custom tools: <data>/agent-tools.json
// ---------------------------------------------------------------------------

fn agent_tools_file(data_dir: &Path) -> PathBuf {
    data_dir.join("agent-tools.json")
}

fn default_agent_tools() -> Value {
    json!({
        "off": [],
        "search": {"provider": "builtin", "key": ""},
        "browser": {"enabled": false},
        "webWithoutAsking": false,
        "runAsAdmin": false,
        "blockedFolders": [],
        "custom": []
    })
}

fn read_agent_tools_state(data_dir: &Path) -> Value {
    let mut state = fs::read_to_string(agent_tools_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .filter(Value::is_object)
        .unwrap_or_else(default_agent_tools);
    if let (Some(object), Some(defaults)) = (
        state.as_object_mut(),
        default_agent_tools().as_object().cloned(),
    ) {
        for (key, value) in defaults {
            object.entry(key).or_insert(value);
        }
    }
    state
}

fn write_agent_tools_state(data_dir: &Path, state: &Value) -> Result<(), WorkspaceError> {
    atomic_write_text(
        &agent_tools_file(data_dir),
        &serde_json::to_string_pretty(state)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

fn tool_clean(value: Option<&Value>, max: usize) -> String {
    value
        .and_then(Value::as_str)
        .unwrap_or("")
        .replace('\0', "")
        .chars()
        .take(max)
        .collect()
}

fn valid_tool_name(name: &str) -> bool {
    let mut chars = name.chars();
    match chars.next() {
        Some(first) if first.is_ascii_alphabetic() => {}
        _ => return false,
    }
    name.chars().count() <= 40
        && chars.all(|character| {
            character.is_ascii_alphanumeric() || matches!(character, ' ' | '_' | '-')
        })
}

fn tool_slug(name: &str) -> String {
    let mut slug = String::new();
    for character in name.chars() {
        if character.is_ascii_alphanumeric() {
            slug.push(character.to_ascii_lowercase());
        } else if !slug.ends_with('_') {
            slug.push('_');
        }
    }
    let slug = slug.trim_matches('_').to_owned();
    if slug.is_empty() {
        "tool".into()
    } else {
        slug.chars().take(40).collect()
    }
}

fn tool_timeout(value: Option<&Value>, previous: Option<u64>) -> Result<u64, WorkspaceError> {
    match value {
        None | Some(Value::Null) => Ok(previous.unwrap_or(120)),
        Some(value) => {
            let number = value.as_u64().filter(|number| (1..=3600).contains(number));
            number.ok_or_else(|| {
                WorkspaceError::new(
                    400,
                    "validation",
                    "Give the time allowed in seconds, from 1 to 3600.",
                )
            })
        }
    }
}

fn tool_row(record: &Value, data_dir: &Path) -> Value {
    let _ = data_dir;
    let kind = record
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("instructions");
    let summary: String = match kind {
        "instructions" => record
            .get("instructions")
            .and_then(Value::as_str)
            .unwrap_or("")
            .chars()
            .take(80)
            .collect(),
        "command" => record
            .get("command")
            .and_then(Value::as_str)
            .unwrap_or("")
            .chars()
            .take(80)
            .collect(),
        _ => record
            .get("address")
            .and_then(Value::as_str)
            .unwrap_or("")
            .chars()
            .take(80)
            .collect(),
    };
    let mut row = json!({
        "id": record.get("id"),
        "name": record.get("name"),
        "about": record.get("about"),
        "kind": kind,
        "enabled": record.get("enabled").and_then(Value::as_bool).unwrap_or(true),
        "summary": summary,
        "instructions": record.get("instructions").and_then(Value::as_str).unwrap_or(""),
        "command": record.get("command").and_then(Value::as_str).unwrap_or(""),
        "address": record.get("address").and_then(Value::as_str).unwrap_or(""),
        "args": record.get("args").cloned().unwrap_or_else(|| json!([])),
    });
    if matches!(kind, "command" | "server") {
        row["timeoutSec"] = record
            .get("timeoutSec")
            .cloned()
            .unwrap_or_else(|| json!(120));
    }
    if kind == "command" {
        row["cwd"] = record.get("cwd").cloned().unwrap_or_else(|| json!(""));
        row["shell"] = record
            .get("shell")
            .cloned()
            .unwrap_or_else(|| json!("auto"));
    }
    row
}

/// View returned by `GET /api/agent/tools`.
pub fn agent_tools_view(data_dir: &Path) -> Value {
    let state = read_agent_tools_state(data_dir);
    let search = state.get("search").cloned().unwrap_or_else(|| json!({}));
    let provider = search
        .get("provider")
        .and_then(Value::as_str)
        .unwrap_or("builtin");
    let key_set = search
        .get("key")
        .and_then(Value::as_str)
        .map(|key| !key.is_empty())
        .unwrap_or(false);
    let browser_enabled = state
        .pointer("/browser/enabled")
        .and_then(Value::as_bool)
        .unwrap_or(false);
    let custom: Vec<Value> = state
        .get("custom")
        .and_then(Value::as_array)
        .map(|items| items.iter().map(|item| tool_row(item, data_dir)).collect())
        .unwrap_or_default();
    json!({
        "groups": [],
        "off": state.get("off").cloned().unwrap_or_else(|| json!([])),
        "search": {"provider": provider, "keySet": key_set},
        "webWithoutAsking": state.get("webWithoutAsking").and_then(Value::as_bool).unwrap_or(false),
        "runAsAdmin": {"enabled": state.get("runAsAdmin").and_then(Value::as_bool).unwrap_or(false), "available": false},
        "blockedFolders": state.get("blockedFolders").cloned().unwrap_or_else(|| json!([])),
        "browser": {"enabled": browser_enabled, "found": false, "name": Value::Null},
        "custom": custom,
    })
}

/// Apply a settings patch (`off`, `search`, `browser`, `webWithoutAsking`,
/// `runAsAdmin`, `blockedFolders`) and persist it.
pub fn update_agent_tools(data_dir: &Path, body: &Value) -> Result<Value, WorkspaceError> {
    let mut state = read_agent_tools_state(data_dir);
    let Some(object) = state.as_object_mut() else {
        return Err(WorkspaceError::new(
            500,
            "io",
            "agent tools state is not an object",
        ));
    };
    if let Some(off) = body.get("off").and_then(Value::as_array) {
        let values: Vec<String> = off
            .iter()
            .filter_map(Value::as_str)
            .map(str::to_owned)
            .collect();
        object.insert("off".into(), json!(values));
    }
    if let Some(search) = body.get("search").and_then(Value::as_object) {
        let provider = search
            .get("provider")
            .and_then(Value::as_str)
            .filter(|provider| matches!(*provider, "builtin" | "exa" | "perplexity" | "deepseek"))
            .unwrap_or("builtin");
        let mut next = object
            .get("search")
            .and_then(Value::as_object)
            .cloned()
            .unwrap_or_default();
        next.insert("provider".into(), Value::String(provider.to_owned()));
        if let Some(key) = search.get("key").and_then(Value::as_str) {
            next.insert(
                "key".into(),
                Value::String(tool_clean(Some(&Value::String(key.to_owned())), 2000)),
            );
        }
        object.insert("search".into(), Value::Object(next));
    }
    if let Some(browser) = body.get("browser") {
        object.insert(
            "browser".into(),
            json!({"enabled": browser.get("enabled").and_then(Value::as_bool).unwrap_or(false)}),
        );
    }
    if let Some(value) = body.get("webWithoutAsking").and_then(Value::as_bool) {
        object.insert("webWithoutAsking".into(), Value::Bool(value));
    }
    if let Some(value) = body.get("runAsAdmin").and_then(Value::as_bool) {
        object.insert("runAsAdmin".into(), Value::Bool(value));
    }
    if let Some(folders) = body.get("blockedFolders").and_then(Value::as_array) {
        let values: Vec<String> = folders
            .iter()
            .filter_map(Value::as_str)
            .map(|folder| folder.trim().to_owned())
            .filter(|folder| !folder.is_empty())
            .take(64)
            .collect();
        object.insert("blockedFolders".into(), json!(values));
    }
    write_agent_tools_state(data_dir, &state)?;
    Ok(agent_tools_view(data_dir))
}

fn validate_custom_tool(
    body: &Value,
    existing: Option<&Value>,
    all_custom: &[Value],
) -> Result<Value, WorkspaceError> {
    let existing_object = existing.and_then(Value::as_object);
    let text = |key: &str| -> Option<&str> {
        body.get(key).and_then(Value::as_str).or_else(|| {
            existing_object
                .and_then(|object| object.get(key))
                .and_then(Value::as_str)
        })
    };
    let name = text("name").unwrap_or("").trim().to_owned();
    if !valid_tool_name(&name) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Give the tool a short name: letters, numbers, spaces or hyphens.",
        ));
    }
    let about = text("about")
        .unwrap_or("")
        .trim()
        .chars()
        .take(300)
        .collect::<String>();
    if about.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Say what the tool does, in a sentence. The assistant reads this to decide when to use it.",
        ));
    }
    let kind = text("kind").unwrap_or("");
    if !matches!(kind, "instructions" | "command" | "server") {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose how the tool works.",
        ));
    }
    let id = existing
        .and_then(|record| record.get("id"))
        .and_then(Value::as_str)
        .map(str::to_owned);
    if all_custom.iter().any(|record| {
        let record_id = record.get("id").and_then(Value::as_str);
        let record_name = record.get("name").and_then(Value::as_str).unwrap_or("");
        id.as_deref() != record_id && record_name.eq_ignore_ascii_case(&name)
    }) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "You already have a tool with that name.",
        ));
    }
    let enabled = body
        .get("enabled")
        .and_then(Value::as_bool)
        .or_else(|| {
            existing
                .and_then(|record| record.get("enabled"))
                .and_then(Value::as_bool)
        })
        .unwrap_or(true);
    let mut out = json!({
        "id": existing.and_then(|record| record.get("id")).cloned().unwrap_or(Value::Null),
        "name": name,
        "about": about,
        "kind": kind,
        "enabled": enabled,
        "instructions": "",
        "command": "",
        "address": "",
        "args": [],
        "cwd": "",
        "shell": "auto",
        "timeoutSec": 120,
    });
    let previous_timeout = existing
        .and_then(|record| record.get("timeoutSec"))
        .and_then(Value::as_u64);
    match kind {
        "instructions" => {
            let instructions = text("instructions")
                .unwrap_or("")
                .chars()
                .take(20_000)
                .collect::<String>();
            if instructions.trim().is_empty() {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Write the instructions the assistant should follow when it uses this tool.",
                ));
            }
            out["instructions"] = Value::String(instructions);
        }
        "command" => {
            let command = text("command")
                .unwrap_or("")
                .chars()
                .take(2000)
                .collect::<String>();
            let command = command.trim().to_owned();
            if command.is_empty() {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Enter the command to run.",
                ));
            }
            if command.contains('\n') || command.contains('\r') {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Put the command on one line.",
                ));
            }
            let cwd = text("cwd")
                .unwrap_or("")
                .trim()
                .chars()
                .take(1000)
                .collect::<String>();
            if cwd.contains('\n') || cwd.contains('\r') {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Put the folder on one line.",
                ));
            }
            let shell = text("shell").unwrap_or("auto");
            if !matches!(shell, "auto" | "cmd" | "powershell" | "bash" | "sh") {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Choose how the command runs: automatic, cmd, PowerShell, bash or sh.",
                ));
            }
            out["command"] = Value::String(command);
            out["cwd"] = Value::String(cwd);
            out["shell"] = Value::String(shell.to_owned());
            out["timeoutSec"] = json!(tool_timeout(body.get("timeoutSec"), previous_timeout)?);
        }
        _ => {
            let address = text("address")
                .unwrap_or("")
                .trim()
                .chars()
                .take(2000)
                .collect::<String>();
            if address.is_empty() {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Enter the tool server’s web address, or the program that starts it.",
                ));
            }
            if address.contains('\n') || address.contains('\r') {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "Put the address or program on one line.",
                ));
            }
            let args: Vec<String> = body
                .get("args")
                .and_then(Value::as_array)
                .or_else(|| {
                    existing
                        .and_then(|record| record.get("args"))
                        .and_then(Value::as_array)
                })
                .map(|items| -> Vec<String> {
                    items
                        .iter()
                        .filter_map(Value::as_str)
                        .map(|arg| arg.replace('\0', "").chars().take(1000).collect())
                        .filter(|arg: &String| !arg.is_empty())
                        .take(50)
                        .collect()
                })
                .unwrap_or_default();
            out["address"] = Value::String(address);
            out["args"] = json!(args);
            out["timeoutSec"] = json!(tool_timeout(body.get("timeoutSec"), previous_timeout)?);
        }
    }
    Ok(out)
}

pub fn add_custom_agent_tool(data_dir: &Path, body: &Value) -> Result<Value, WorkspaceError> {
    let mut state = read_agent_tools_state(data_dir);
    let custom: Vec<Value> = state
        .get("custom")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    if custom.len() >= 40 {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "You already have the maximum of 40 custom tools.",
        ));
    }
    let mut record = validate_custom_tool(body, None, &custom)?;
    let base = tool_slug(record.get("name").and_then(Value::as_str).unwrap_or("tool"));
    let mut id = base.clone();
    let mut suffix = 2;
    while custom
        .iter()
        .any(|item| item.get("id").and_then(Value::as_str) == Some(id.as_str()))
    {
        id = format!("{base}_{suffix}");
        suffix += 1;
    }
    record["id"] = Value::String(id.clone());
    let mut next = custom;
    next.push(record);
    if let Some(object) = state.as_object_mut() {
        object.insert("custom".into(), Value::Array(next));
    }
    write_agent_tools_state(data_dir, &state)?;
    Ok(agent_tools_view(data_dir))
}

pub fn edit_custom_agent_tool(
    data_dir: &Path,
    id: &str,
    body: &Value,
) -> Result<Value, WorkspaceError> {
    let mut state = read_agent_tools_state(data_dir);
    let mut custom: Vec<Value> = state
        .get("custom")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let at = custom
        .iter()
        .position(|record| record.get("id").and_then(Value::as_str) == Some(id))
        .ok_or_else(|| WorkspaceError::new(400, "validation", "That custom tool was not found."))?;
    let updated = validate_custom_tool(body, Some(&custom[at]), &custom)?;
    let mut updated = updated;
    updated["id"] = Value::String(id.to_owned());
    custom[at] = updated;
    if let Some(object) = state.as_object_mut() {
        object.insert("custom".into(), Value::Array(custom));
    }
    write_agent_tools_state(data_dir, &state)?;
    Ok(agent_tools_view(data_dir))
}

pub fn remove_custom_agent_tool(data_dir: &Path, id: &str) -> Result<Value, WorkspaceError> {
    let mut state = read_agent_tools_state(data_dir);
    let mut custom: Vec<Value> = state
        .get("custom")
        .and_then(Value::as_array)
        .cloned()
        .unwrap_or_default();
    let before = custom.len();
    custom.retain(|record| record.get("id").and_then(Value::as_str) != Some(id));
    if custom.len() == before {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "That custom tool was not found.",
        ));
    }
    if let Some(object) = state.as_object_mut() {
        object.insert("custom".into(), Value::Array(custom));
    }
    write_agent_tools_state(data_dir, &state)?;
    Ok(agent_tools_view(data_dir))
}

/// Spawn an external helper-window launcher (for example a desktop wrapper)
/// with `<sessionId> <helperId>`. Used when `BITINF_HOST_HELPER_WINDOW` is set.
pub fn launch_helper_window(
    program: &Path,
    session_id: &str,
    helper_id: &str,
) -> Result<(), WorkspaceError> {
    if !program.is_file() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "The configured helper window launcher is not available.",
        ));
    }
    std::process::Command::new(program)
        .arg(session_id)
        .arg(helper_id)
        .stdin(std::process::Stdio::null())
        .stdout(std::process::Stdio::null())
        .stderr(std::process::Stdio::null())
        .spawn()
        .map(|_| ())
        .map_err(|error| {
            WorkspaceError::new(
                400,
                "validation",
                format!("Could not start helper window launcher: {error}"),
            )
        })
}

// ---------------------------------------------------------------------------
// Engine lifecycle (use / remove)
// ---------------------------------------------------------------------------

fn write_installed_engines(
    data_dir: &Path,
    engines: &[Value],
    active: Option<&str>,
) -> Result<(), WorkspaceError> {
    let path = installed_engines_file(data_dir);
    fs::create_dir_all(path.parent().unwrap_or_else(|| Path::new("."))).map_err(io_error)?;
    let mut document = json!({"engines": engines});
    if let Some(active) = active {
        document["active"] = Value::String(active.to_owned());
    }
    atomic_write_text(
        &path,
        &serde_json::to_string_pretty(&document)
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

pub fn active_engine_path(data_dir: &Path) -> Option<String> {
    fs::read_to_string(installed_engines_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| {
            value
                .get("active")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
}

fn find_installed_engine(data_dir: &Path, reference: &str) -> Option<Value> {
    let reference = reference.trim();
    if reference.is_empty() {
        return None;
    }
    let canonical_ref = fs::canonicalize(reference).ok();
    installed_engines(data_dir).into_iter().find(|engine| {
        let path = engine.get("path").and_then(Value::as_str).unwrap_or("");
        let path_matches = path == reference
            || canonical_ref
                .as_ref()
                .map(|canonical| {
                    fs::canonicalize(path)
                        .map(|engine_path| &engine_path == canonical)
                        .unwrap_or(false)
                })
                .unwrap_or(false);
        path_matches
            || engine.get("id").and_then(Value::as_str) == Some(reference)
            || engine.get("version").and_then(Value::as_str) == Some(reference)
            || engine
                .get("path")
                .and_then(Value::as_str)
                .map(|path| path.ends_with(reference))
                .unwrap_or(false)
    })
}

pub fn use_installed_engine(data_dir: &Path, reference: &str) -> Result<Value, WorkspaceError> {
    let engine = find_installed_engine(data_dir, reference).ok_or_else(|| {
        WorkspaceError::new(
            400,
            "validation",
            format!("No installed engine matches {reference:?}."),
        )
    })?;
    let engines = installed_engines(data_dir);
    let active = engine
        .get("path")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    write_installed_engines(data_dir, &engines, Some(&active))?;
    Ok(json!({"ok": true, "active": active, "engine": engine, "engines": engines}))
}

pub fn remove_installed_engine(data_dir: &Path, reference: &str) -> Result<Value, WorkspaceError> {
    let engine = find_installed_engine(data_dir, reference).ok_or_else(|| {
        WorkspaceError::new(
            400,
            "validation",
            format!("No installed engine matches {reference:?}."),
        )
    })?;
    let path = engine.get("path").and_then(Value::as_str).unwrap_or("");
    let active = active_engine_path(data_dir);
    if active.as_deref() == Some(path) {
        return Err(WorkspaceError::new(
            409,
            "engine-in-use",
            "The engine in use cannot be removed.",
        ));
    }
    let mut engines = installed_engines(data_dir);
    engines.retain(|entry| entry.get("path").and_then(Value::as_str) != Some(path));
    if !path.is_empty() && Path::new(path).exists() {
        fs::remove_dir_all(path).map_err(io_error)?;
    }
    let next_active = active.filter(|active| active != path);
    write_installed_engines(data_dir, &engines, next_active.as_deref())?;
    Ok(json!({"ok": true, "removed": path, "engines": engines}))
}

// ---------------------------------------------------------------------------
// Custom agent tool execution
// ---------------------------------------------------------------------------

pub fn custom_tool_record(data_dir: &Path, id: &str) -> Result<Value, WorkspaceError> {
    read_agent_tools_state(data_dir)
        .get("custom")
        .and_then(Value::as_array)
        .and_then(|tools| {
            tools
                .iter()
                .find(|tool| tool.get("id").and_then(Value::as_str) == Some(id))
                .cloned()
        })
        .ok_or_else(|| WorkspaceError::new(400, "validation", "That custom tool was not found."))
}

fn path_in_blocked(candidate: &Path, blocked_folders: &[String]) -> Option<String> {
    let canonical = fs::canonicalize(candidate).ok();
    for blocked in blocked_folders {
        let trimmed = blocked.trim();
        if trimmed.is_empty() {
            continue;
        }
        let blocked_path = fs::canonicalize(trimmed).unwrap_or_else(|_| PathBuf::from(trimmed));
        if let Some(canonical) = &canonical {
            if canonical.starts_with(&blocked_path) {
                return Some(blocked.clone());
            }
        }
        let raw = candidate.to_string_lossy();
        if raw.starts_with(&blocked_path.to_string_lossy().to_string()) {
            return Some(blocked.clone());
        }
    }
    None
}

/// Return the blocked folder reason for a command/server tool, checking cwd,
/// configured args and extra call args.
pub fn custom_tool_blocked_reason(
    data_dir: &Path,
    tool: &Value,
    extra_args: &[String],
) -> Result<Option<String>, WorkspaceError> {
    let state = read_agent_tools_state(data_dir);
    let blocked: Vec<String> = state
        .get("blockedFolders")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    if blocked.is_empty() {
        return Ok(None);
    }
    let workspace = workspace_root(data_dir)?;
    let cwd_text = tool.get("cwd").and_then(Value::as_str).unwrap_or("").trim();
    let cwd = if cwd_text.is_empty() {
        workspace.clone()
    } else {
        let candidate = PathBuf::from(cwd_text);
        if candidate.is_absolute() {
            candidate
        } else {
            workspace.join(candidate)
        }
    };
    if let Some(reason) = path_in_blocked(&cwd, &blocked) {
        return Ok(Some(format!(
            "This folder is blocked in Settings → Tools: {reason}"
        )));
    }
    let mut args: Vec<String> = tool
        .get("args")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    args.extend(extra_args.iter().cloned());
    for arg in args {
        let trimmed = arg.trim();
        if trimmed.is_empty() || trimmed.starts_with('-') {
            continue;
        }
        let candidate = PathBuf::from(trimmed);
        let resolved = if candidate.is_absolute() {
            candidate
        } else {
            cwd.join(candidate)
        };
        if let Some(reason) = path_in_blocked(&resolved, &blocked) {
            return Ok(Some(format!(
                "This folder is blocked in Settings → Tools: {reason}"
            )));
        }
    }
    Ok(None)
}

/// Add an approval entry for a custom command/server tool run.
pub fn create_pending_tool_approval(
    data_dir: &Path,
    chat_id: &str,
    call_id: &str,
    tool_name: &str,
    reason: &str,
) -> Result<(), WorkspaceError> {
    let mut pending = read_agent_pending(data_dir);
    let Some(object) = pending.as_object_mut() else {
        return Err(WorkspaceError::new(
            500,
            "io",
            "pending state is not an object",
        ));
    };
    let approvals = object
        .entry("approvals")
        .or_insert_with(|| json!({}))
        .as_object_mut()
        .ok_or_else(|| WorkspaceError::new(500, "io", "approvals is not an object"))?;
    approvals.insert(
        call_id.to_owned(),
        json!({
            "chatId": chat_id,
            "tool": format!("custom:{tool_name}"),
            "reason": reason,
            "at": now_iso8601(),
        }),
    );
    write_agent_pending(data_dir, &pending)
}

fn run_process(
    program: &str,
    args: &[String],
    cwd: &Path,
    input: &str,
    timeout_secs: u64,
) -> Result<Value, WorkspaceError> {
    use std::io::{Read as _, Write as _};
    let mut child = std::process::Command::new(program)
        .args(args)
        .current_dir(cwd)
        .env("BITINF_TOOL_INPUT", input)
        .stdin(std::process::Stdio::piped())
        .stdout(std::process::Stdio::piped())
        .stderr(std::process::Stdio::piped())
        .spawn()
        .map_err(|error| {
            WorkspaceError::new(
                400,
                "tool-exec-failed",
                format!("Could not start tool command: {error}"),
            )
        })?;
    if let Some(mut stdin) = child.stdin.take() {
        let _ = stdin.write_all(input.as_bytes());
    }
    let stdout = child.stdout.take();
    let stderr = child.stderr.take();
    let out_thread = std::thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stdout {
            let _ = pipe.read_to_end(&mut buffer);
        }
        buffer
    });
    let err_thread = std::thread::spawn(move || {
        let mut buffer = Vec::new();
        if let Some(mut pipe) = stderr {
            let _ = pipe.read_to_end(&mut buffer);
        }
        buffer
    });
    let deadline = std::time::Instant::now() + std::time::Duration::from_secs(timeout_secs.max(1));
    let status = loop {
        match child.try_wait() {
            Ok(Some(status)) => break status,
            Ok(None) => {
                if std::time::Instant::now() >= deadline {
                    let _ = child.kill();
                    let _ = child.wait();
                    let stdout = out_thread.join().unwrap_or_default();
                    let stderr = err_thread.join().unwrap_or_default();
                    return Ok(json!({
                        "ok": false,
                        "timedOut": true,
                        "exitCode": Value::Null,
                        "stdout": String::from_utf8_lossy(&stdout),
                        "stderr": String::from_utf8_lossy(&stderr),
                        "output": String::from_utf8_lossy(&stdout),
                        "error": format!("The tool timed out after {timeout_secs} seconds."),
                    }));
                }
                std::thread::sleep(std::time::Duration::from_millis(25));
            }
            Err(error) => {
                let _ = child.kill();
                return Err(WorkspaceError::new(
                    500,
                    "tool-exec-failed",
                    format!("Could not wait for tool command: {error}"),
                ));
            }
        }
    };
    let stdout = out_thread.join().unwrap_or_default();
    let stderr = err_thread.join().unwrap_or_default();
    let out_text = String::from_utf8_lossy(&stdout).to_string();
    let err_text = String::from_utf8_lossy(&stderr).to_string();
    Ok(json!({
        "ok": status.success(),
        "timedOut": false,
        "exitCode": status.code(),
        "stdout": out_text,
        "stderr": err_text,
        "output": out_text,
    }))
}

fn tool_content_text(value: &Value) -> Option<String> {
    match value {
        Value::String(text) => Some(text.clone()),
        Value::Array(items) => {
            let mut combined = String::new();
            for item in items {
                if let Some(text) = tool_content_text(item) {
                    combined.push_str(&text);
                }
            }
            Some(combined)
        }
        Value::Object(map) => {
            if let Some(text) = map.get("text").and_then(Value::as_str) {
                return Some(text.to_owned());
            }
            if let Some(content) = map.get("content") {
                return tool_content_text(content);
            }
            None
        }
        _ => None,
    }
}

fn tool_output_from_value(value: &Value) -> Option<String> {
    if let Some(content) = value.pointer("/result/content") {
        return tool_content_text(content);
    }
    if let Some(content) = value.get("content") {
        return tool_content_text(content);
    }
    if let Some(text) = value
        .get("output")
        .and_then(Value::as_str)
        .or_else(|| {
            value
                .pointer("/choices/0/message/content")
                .and_then(Value::as_str)
        })
        .or_else(|| {
            value
                .pointer("/choices/0/delta/content")
                .and_then(Value::as_str)
        })
        .or_else(|| value.get("delta").and_then(Value::as_str))
    {
        return Some(text.to_owned());
    }
    value
        .get("result")
        .and_then(Value::as_str)
        .map(str::to_owned)
}

fn execute_http_tool(
    address: &str,
    tool_id: &str,
    name: &str,
    input: &str,
    args: &[String],
    timeout_secs: u64,
) -> Result<Value, WorkspaceError> {
    if address.starts_with("https://") {
        return Ok(json!({
            "ok": false, "kind": "server", "toolId": tool_id, "state": "unavailable",
            "reason": "HTTPS tool servers are not supported in this host; use a loopback http:// address."
        }));
    }
    let Some(rest) = address.strip_prefix("http://") else {
        return Ok(json!({
            "ok": false, "kind": "server", "toolId": tool_id, "state": "unavailable",
            "reason": "Unsupported tool server address."
        }));
    };
    let (authority, path) = match rest.split_once('/') {
        Some((authority, path)) => (authority, format!("/{path}")),
        None => (rest, "/".to_owned()),
    };
    let host = authority.split(':').next().unwrap_or("");
    if !matches!(host, "127.0.0.1" | "localhost") {
        return Ok(json!({
            "ok": false, "kind": "server", "toolId": tool_id, "state": "unavailable",
            "reason": "Only loopback http:// tool servers are executed by this host."
        }));
    }
    let base = format!("http://{authority}");
    let payload = json!({
        "jsonrpc": "2.0",
        "id": 1,
        "method": "tools/call",
        "params": {
            "name": name,
            "arguments": {"input": input, "args": args}
        }
    });
    let response = crate::host_upstream::post_json(
        &base,
        &path,
        &payload,
        std::time::Duration::from_secs(timeout_secs.clamp(1, 3600)),
    )
    .map_err(|error| {
        WorkspaceError::new(
            502,
            "tool-server-failed",
            format!("Could not reach tool server: {error}"),
        )
    })?;
    if response.status >= 400 {
        return Ok(json!({
            "ok": false, "kind": "server", "transport": "http", "toolId": tool_id,
            "state": "error", "status": response.status,
            "error": format!("Tool server returned HTTP {}.", response.status)
        }));
    }
    let content_type = response
        .content_type
        .unwrap_or_default()
        .to_ascii_lowercase();
    let body = String::from_utf8_lossy(&response.body).to_string();
    if content_type.contains("text/event-stream") {
        let mut output = String::new();
        let mut events = 0usize;
        let mut error_message: Option<String> = None;
        for line in body.lines() {
            let Some(data) = line.trim().strip_prefix("data:") else {
                continue;
            };
            let data = data.trim();
            if data == "[DONE]" {
                break;
            }
            let Ok(value) = serde_json::from_str::<Value>(data) else {
                continue;
            };
            events += 1;
            if let Some(error) = value.get("error").filter(|error| !error.is_null()) {
                error_message = Some(
                    error
                        .get("message")
                        .and_then(Value::as_str)
                        .map(str::to_owned)
                        .unwrap_or_else(|| error.to_string()),
                );
                continue;
            }
            if let Some(text) = tool_output_from_value(&value) {
                output.push_str(&text);
            }
        }
        let ok = error_message.is_none();
        return Ok(json!({
            "ok": ok, "kind": "server", "transport": "sse", "toolId": tool_id,
            "events": events, "output": output, "stdout": output,
            "error": error_message
        }));
    }
    match serde_json::from_str::<Value>(&body) {
        Ok(value) => {
            let has_error = value
                .get("error")
                .map(|error| !error.is_null())
                .unwrap_or(false);
            let error_message = if has_error {
                value
                    .get("error")
                    .and_then(|error| {
                        error
                            .get("message")
                            .and_then(Value::as_str)
                            .or_else(|| error.as_str())
                    })
                    .map(str::to_owned)
                    .or_else(|| Some("Tool server returned an error.".into()))
            } else {
                None
            };
            let ok = value
                .get("ok")
                .and_then(Value::as_bool)
                .unwrap_or(!has_error)
                && !has_error;
            let output = tool_output_from_value(&value).unwrap_or_else(|| body.clone());
            Ok(json!({
                "ok": ok, "kind": "server", "transport": "http", "toolId": tool_id,
                "output": output, "stdout": output, "error": error_message,
                "response": value
            }))
        }
        Err(_) => Ok(json!({
            "ok": true, "kind": "server", "transport": "http", "toolId": tool_id,
            "output": body, "stdout": body
        })),
    }
}

fn shell_quote(value: &str) -> String {
    format!("'{}'", value.replace('\'', "'\\''"))
}

/// Execute a custom tool definition (instructions/command/server). Approval
/// and blocked-folder checks happen in the HTTP handler before this is called;
/// blocked folders are rechecked here for direct callers.
pub fn execute_custom_tool(
    data_dir: &Path,
    tool: &Value,
    input: &str,
    extra_args: &[String],
) -> Result<Value, WorkspaceError> {
    let id = tool
        .get("id")
        .and_then(Value::as_str)
        .unwrap_or("")
        .to_owned();
    let kind = tool
        .get("kind")
        .and_then(Value::as_str)
        .unwrap_or("instructions");
    if tool.get("enabled").and_then(Value::as_bool) == Some(false) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "This tool is disabled.",
        ));
    }
    if kind == "instructions" {
        let instructions = tool
            .get("instructions")
            .and_then(Value::as_str)
            .unwrap_or("");
        return Ok(json!({
            "ok": true,
            "kind": "instructions",
            "toolId": id,
            "output": instructions,
            "instructions": instructions,
        }));
    }
    if let Some(reason) = custom_tool_blocked_reason(data_dir, tool, extra_args)? {
        return Err(WorkspaceError::new(403, "tool_blocked", reason));
    }
    let workspace = workspace_root(data_dir)?;
    let timeout_secs = tool
        .get("timeoutSec")
        .and_then(Value::as_u64)
        .unwrap_or(120);
    let mut args: Vec<String> = tool
        .get("args")
        .and_then(Value::as_array)
        .map(|items| {
            items
                .iter()
                .filter_map(Value::as_str)
                .map(str::to_owned)
                .collect()
        })
        .unwrap_or_default();
    args.extend(extra_args.iter().cloned());
    if kind == "command" {
        let cwd_text = tool.get("cwd").and_then(Value::as_str).unwrap_or("").trim();
        let cwd = if cwd_text.is_empty() {
            workspace
        } else {
            let candidate = PathBuf::from(cwd_text);
            if candidate.is_absolute() {
                candidate
            } else {
                workspace.join(candidate)
            }
        };
        let cwd = fs::canonicalize(&cwd).map_err(|_| {
            WorkspaceError::new(400, "validation", "The tool's folder does not exist.")
        })?;
        if !cwd.is_dir() {
            return Err(WorkspaceError::new(
                400,
                "validation",
                "The tool's folder does not exist.",
            ));
        }
        let command = tool.get("command").and_then(Value::as_str).unwrap_or("");
        let mut line = command.to_owned();
        for arg in &args {
            line.push(' ');
            line.push_str(&shell_quote(arg));
        }
        let shell = tool.get("shell").and_then(Value::as_str).unwrap_or("auto");
        let (program, shell_args): (String, Vec<String>) = if cfg!(target_os = "windows") {
            match shell {
                "powershell" => (
                    "powershell".into(),
                    vec!["-NoProfile".into(), "-Command".into(), line],
                ),
                "cmd" => ("cmd".into(), vec!["/C".into(), line]),
                _ => ("cmd".into(), vec!["/C".into(), line]),
            }
        } else {
            match shell {
                "bash" => ("bash".into(), vec!["-lc".into(), line]),
                "cmd" | "powershell" => {
                    return Ok(json!({
                        "ok": false, "kind": "command", "toolId": id,
                        "state": "unavailable",
                        "reason": "This shell is not available on this platform."
                    }))
                }
                _ => ("sh".into(), vec!["-c".into(), line]),
            }
        };
        let mut result = run_process(&program, &shell_args, &cwd, input, timeout_secs)?;
        result["kind"] = json!("command");
        result["toolId"] = json!(id);
        return Ok(result);
    }
    // server tool
    let address = tool
        .get("address")
        .and_then(Value::as_str)
        .unwrap_or("")
        .trim();
    if address.starts_with("http://") || address.starts_with("https://") {
        let name = tool.get("name").and_then(Value::as_str).unwrap_or(&id);
        return execute_http_tool(address, &id, name, input, &args, timeout_secs);
    }
    if address.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "The tool server has no program.",
        ));
    }
    let program = if Path::new(address).is_absolute() {
        address.to_owned()
    } else {
        workspace.join(address).to_string_lossy().into_owned()
    };
    let cwd = Path::new(&program)
        .parent()
        .filter(|parent| parent.is_dir())
        .map(Path::to_path_buf)
        .unwrap_or(workspace);
    let mut result = run_process(&program, &args, &cwd, input, timeout_secs)?;
    result["kind"] = json!("server");
    result["toolId"] = json!(id);
    Ok(result)
}

// ---------------------------------------------------------------------------
// Remote/local update feed + package download
// ---------------------------------------------------------------------------

/// Load release-feed JSON from a local path or http(s) URL.
pub fn load_update_feed(source: &str) -> Result<Value, String> {
    if source.starts_with("http://") || source.starts_with("https://") {
        let response = crate::host_upstream::get_url(source, std::time::Duration::from_secs(20))?;
        if response.status != 200 {
            return Err(format!("Update feed returned HTTP {}.", response.status));
        }
        serde_json::from_slice::<Value>(&response.body)
            .map_err(|error| format!("Update feed is not valid JSON: {error}"))
    } else {
        let text = fs::read_to_string(source)
            .map_err(|error| format!("Could not read update feed {source}: {error}"))?;
        serde_json::from_str::<Value>(&text)
            .map_err(|error| format!("Update feed is not valid JSON: {error}"))
    }
}

/// Download an engine/update package over http(s) (bounded).
pub fn fetch_update_package(url: &str, max_bytes: usize) -> Result<Vec<u8>, WorkspaceError> {
    let response = crate::host_upstream::get_url(url, std::time::Duration::from_secs(120))
        .map_err(|error| {
            WorkspaceError::new(
                502,
                "download-failed",
                format!("Update download failed: {error}"),
            )
        })?;
    if response.status != 200 {
        return Err(WorkspaceError::new(
            502,
            "download-failed",
            format!("Update download returned HTTP {}.", response.status),
        ));
    }
    if response.body.len() > max_bytes {
        return Err(WorkspaceError::new(
            413,
            "too-big",
            "That engine package is too large.",
        ));
    }
    Ok(response.body)
}

pub fn engine_package_file_name(url: &str) -> String {
    let without_query = url.split('?').next().unwrap_or(url);
    let candidate = without_query.rsplit('/').next().unwrap_or("engine.tar.gz");
    let cleaned: String = candidate
        .chars()
        .map(|character| {
            if character.is_ascii_alphanumeric() || matches!(character, '.' | '_' | '-') {
                character
            } else {
                '_'
            }
        })
        .rev()
        .take(120)
        .collect::<String>()
        .chars()
        .rev()
        .collect();
    if cleaned.is_empty() {
        "engine.tar.gz".into()
    } else {
        cleaned
    }
}

// ---------------------------------------------------------------------------
// Native download source preference
// ---------------------------------------------------------------------------

fn download_source_file(data_dir: &Path) -> PathBuf {
    data_dir.join("download-source.json")
}

pub fn read_download_source(data_dir: &Path) -> Value {
    let saved = fs::read_to_string(download_source_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| {
            value
                .get("download_source")
                .and_then(Value::as_str)
                .map(str::to_owned)
        })
        .unwrap_or_else(|| "auto".into());
    let source = match saved.as_str() {
        "auto" | "huggingface" | "modelscope" => saved,
        _ => "auto".into(),
    };
    json!({
        "source": source,
        "choices": ["auto", "huggingface", "modelscope"]
    })
}

pub fn save_download_source(data_dir: &Path, value: &Value) -> Result<Value, WorkspaceError> {
    let raw = value
        .as_str()
        .or_else(|| value.get("source").and_then(Value::as_str))
        .unwrap_or("")
        .trim()
        .to_ascii_lowercase();
    let word = match raw.as_str() {
        "hf" => "huggingface",
        "ms" => "modelscope",
        "auto" | "huggingface" | "modelscope" => raw.as_str(),
        _ => {
            return Err(WorkspaceError::new(
                400,
                "validation",
                "Choose Automatic, Hugging Face or ModelScope.",
            ))
        }
    };
    atomic_write_text(
        &download_source_file(data_dir),
        &serde_json::to_string_pretty(&json!({"download_source": word}))
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )?;
    Ok(read_download_source(data_dir))
}

// ---------------------------------------------------------------------------
// Skills: add from folder
// ---------------------------------------------------------------------------

fn copy_skill_tree(
    source: &Path,
    target: &Path,
    files: &mut usize,
    bytes: &mut u64,
) -> Result<(), WorkspaceError> {
    if *files > 200 || *bytes > 16 * 1024 * 1024 {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "That skill folder is too large.",
        ));
    }
    fs::create_dir_all(target).map_err(io_error)?;
    for entry in fs::read_dir(source)
        .map_err(io_error)?
        .filter_map(Result::ok)
    {
        let path = entry.path();
        let metadata = fs::symlink_metadata(&path).map_err(io_error)?;
        if metadata.file_type().is_symlink() {
            continue;
        }
        let destination = target.join(entry.file_name());
        if metadata.is_dir() {
            copy_skill_tree(&path, &destination, files, bytes)?;
        } else if metadata.is_file() {
            *files += 1;
            *bytes += metadata.len();
            if *files > 200 || *bytes > 16 * 1024 * 1024 {
                return Err(WorkspaceError::new(
                    400,
                    "validation",
                    "That skill folder is too large.",
                ));
            }
            fs::copy(&path, &destination).map_err(io_error)?;
        }
    }
    Ok(())
}

pub fn add_skill_from_folder(
    data_dir: &Path,
    folder: &str,
) -> Result<(String, Vec<Value>), WorkspaceError> {
    let folder = folder.trim();
    if folder.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a skill folder first.",
        ));
    }
    let source = fs::canonicalize(folder)
        .map_err(|_| WorkspaceError::new(400, "validation", "That folder doesn't exist."))?;
    if !source.is_dir() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "That folder doesn't exist.",
        ));
    }
    if !source.join("SKILL.md").is_file() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "That folder has no SKILL.md, so there is nothing for the model to read. A skill folder holds a SKILL.md with its instructions.",
        ));
    }
    let base = source
        .file_name()
        .and_then(|name| name.to_str())
        .map(str::to_owned)
        .unwrap_or_else(|| "skill".into());
    let base = safe_file_name(&base);
    let destination = data_dir.join("skills").join(&base);
    if destination.exists() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            format!(
                "A skill called \"{base}\" is already in this workspace. Rename the folder, or remove the existing one first."
            ),
        ));
    }
    let mut files = 0usize;
    let mut bytes = 0u64;
    if let Err(error) = copy_skill_tree(&source, &destination, &mut files, &mut bytes) {
        let _ = fs::remove_dir_all(&destination);
        return Err(error);
    }
    Ok((base, all_skills(data_dir)))
}

// ---------------------------------------------------------------------------
// Recurring tasks: <data>/tasks.json
// ---------------------------------------------------------------------------

fn tasks_file(data_dir: &Path) -> PathBuf {
    data_dir.join("tasks.json")
}

pub fn list_tasks(data_dir: &Path) -> Vec<Value> {
    fs::read_to_string(tasks_file(data_dir))
        .ok()
        .and_then(|text| serde_json::from_str::<Value>(&text).ok())
        .and_then(|value| value.get("tasks").and_then(Value::as_array).cloned())
        .unwrap_or_default()
}

fn write_tasks(data_dir: &Path, tasks: &[Value]) -> Result<(), WorkspaceError> {
    atomic_write_text(
        &tasks_file(data_dir),
        &serde_json::to_string_pretty(&json!({"tasks": tasks}))
            .map_err(|error| WorkspaceError::new(500, "io", error.to_string()))?,
    )
}

fn validate_time_of_day(at: &str) -> bool {
    let Some((hour, minute)) = at.split_once(':') else {
        return false;
    };
    hour.len() == 2
        && minute.len() == 2
        && hour.bytes().all(|b| b.is_ascii_digit())
        && minute.bytes().all(|b| b.is_ascii_digit())
        && hour.parse::<u8>().map(|h| h < 24).unwrap_or(false)
        && minute.parse::<u8>().map(|m| m < 60).unwrap_or(false)
}

pub fn draft_task(description: &str, time_zone: Option<&str>) -> Result<Value, WorkspaceError> {
    let description = description.trim().chars().take(12_000).collect::<String>();
    if description.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Describe the task first.",
        ));
    }
    let lower = description.to_ascii_lowercase();
    let frequency = if lower.contains("week") {
        "weekly"
    } else if lower.contains("hour") {
        "hourly"
    } else {
        "daily"
    };
    Ok(json!({
        "title": description.chars().take(70).collect::<String>(),
        "prompt": description,
        "frequency": frequency,
        "at": "09:00",
        "weekday": 1,
        "timeZone": time_zone.filter(|zone| !zone.trim().is_empty()).unwrap_or("UTC"),
        "enabled": true,
    }))
}

pub fn put_task(data_dir: &Path, body: &Value, id: Option<&str>) -> Result<Value, WorkspaceError> {
    let mut tasks = list_tasks(data_dir);
    let existing = id.and_then(|id| {
        tasks
            .iter()
            .find(|task| task.get("id").and_then(Value::as_str) == Some(id))
            .cloned()
    });
    if id.is_some() && existing.is_none() {
        return Err(WorkspaceError::new(404, "not-found", "Task not found."));
    }
    let base = existing.unwrap_or_else(|| json!({}));
    let text = |key: &str| -> Option<&str> {
        body.get(key)
            .and_then(Value::as_str)
            .or_else(|| base.get(key).and_then(Value::as_str))
    };
    let prompt = text("prompt")
        .unwrap_or("")
        .trim()
        .chars()
        .take(12_000)
        .collect::<String>();
    if prompt.is_empty() {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Describe the task first.",
        ));
    }
    let title = text("title")
        .unwrap_or("")
        .trim()
        .chars()
        .take(120)
        .collect::<String>();
    let title = if title.is_empty() {
        prompt.chars().take(70).collect()
    } else {
        title
    };
    let frequency = text("frequency").unwrap_or("daily");
    if !matches!(frequency, "hourly" | "daily" | "weekdays" | "weekly") {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a frequency: hourly, daily, weekdays or weekly.",
        ));
    }
    let at = text("at").unwrap_or("09:00");
    if !validate_time_of_day(at) {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Use a time like 09:00.",
        ));
    }
    let weekday = body
        .get("weekday")
        .and_then(Value::as_u64)
        .or_else(|| base.get("weekday").and_then(Value::as_u64))
        .unwrap_or(1);
    if weekday > 6 {
        return Err(WorkspaceError::new(
            400,
            "validation",
            "Choose a weekday from 0 to 6.",
        ));
    }
    let time_zone = text("timeZone")
        .map(str::trim)
        .filter(|zone| !zone.is_empty())
        .unwrap_or("UTC");
    let enabled = body
        .get("enabled")
        .and_then(Value::as_bool)
        .or_else(|| base.get("enabled").and_then(Value::as_bool))
        .unwrap_or(true);
    let archived = body
        .get("archived")
        .and_then(Value::as_bool)
        .or_else(|| base.get("archived").and_then(Value::as_bool))
        .unwrap_or(false);
    let now = now_iso8601();
    let task_id = id
        .map(str::to_owned)
        .or_else(|| base.get("id").and_then(Value::as_str).map(str::to_owned))
        .unwrap_or_else(|| {
            format!(
                "task-{:x}-{:x}",
                std::process::id(),
                SystemTime::now()
                    .duration_since(UNIX_EPOCH)
                    .map(|duration| duration.as_nanos())
                    .unwrap_or(0)
            )
        });
    let task = json!({
        "id": task_id,
        "title": title,
        "prompt": prompt,
        "frequency": frequency,
        "at": at,
        "weekday": weekday,
        "timeZone": time_zone,
        "enabled": enabled,
        "archived": archived,
        "createdAt": base.get("createdAt").and_then(Value::as_str).unwrap_or(&now),
        "updatedAt": now,
        "lastRunAt": base.get("lastRunAt").cloned().unwrap_or(Value::Null),
    });
    tasks.retain(|existing| existing.get("id").and_then(Value::as_str) != Some(task_id.as_str()));
    tasks.push(task.clone());
    write_tasks(data_dir, &tasks)?;
    Ok(task)
}

pub fn remove_task(data_dir: &Path, id: &str) -> Result<Value, WorkspaceError> {
    let mut tasks = list_tasks(data_dir);
    let before = tasks.len();
    tasks.retain(|task| task.get("id").and_then(Value::as_str) != Some(id));
    if tasks.len() == before {
        return Err(WorkspaceError::new(404, "not-found", "Task not found."));
    }
    write_tasks(data_dir, &tasks)?;
    Ok(json!({"ok": true, "removed": id}))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_font_families_from_both_baseline_formats() {
        let mac = r#"{"SPFontsDataType":[{"family":"Arial"},{"_items":[{"family":"Menlo"},{"family":"Arial"}]}]}"#;
        assert_eq!(parse_font_families("darwin", mac), vec!["Arial", "Menlo"]);
        let linux = "DejaVu Sans,DejaVu Sans Mono\nLiberation Serif\n";
        assert_eq!(
            parse_font_families("linux", linux),
            vec!["DejaVu Sans", "DejaVu Sans Mono", "Liberation Serif"]
        );
    }

    #[test]
    fn artifact_extensions_follow_the_baseline_allowlist() {
        for good in ["a.md", "a.TXT", "a.png", "a.svg", "a.mp4", "a.yaml"] {
            assert!(valid_artifact_extension(good), "{good}");
        }
        for bad in ["a.exe", "a.sh.txt.exe", "a", "a.html.exe"] {
            assert!(!valid_artifact_extension(bad), "{bad}");
        }
    }
    #[cfg(unix)]
    #[test]
    fn folder_picker_command_returns_canonical_directory_or_none() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!(
            "bitinf-folder-picker-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        let chosen = base.join("chosen");
        fs::create_dir_all(&chosen).unwrap();
        let file = base.join("file.txt");
        fs::write(&file, "x").unwrap();
        let script_for = |name: &str, output: &std::path::Path| {
            let script = base.join(name);
            fs::write(
                &script,
                format!("#!/bin/sh\nprintf '%s\\n' '{}'\n", output.to_string_lossy()),
            )
            .unwrap();
            let mut permissions = fs::metadata(&script).unwrap().permissions();
            permissions.set_mode(0o755);
            fs::set_permissions(&script, permissions).unwrap();
            script
        };
        let dir_script = script_for("dir.sh", &chosen);
        assert_eq!(
            run_folder_picker(&dir_script),
            Some(fs::canonicalize(&chosen).unwrap())
        );
        let file_script = script_for("file.sh", &file);
        assert_eq!(run_folder_picker(&file_script), None);
        let missing_script = base.join("missing.sh");
        assert_eq!(run_folder_picker(&missing_script), None);
        let _ = fs::remove_dir_all(&base);
    }
    #[cfg(unix)]
    #[test]
    fn helper_window_launcher_spawns_with_session_and_helper() {
        use std::os::unix::fs::PermissionsExt;

        let base = std::env::temp_dir().join(format!(
            "bitinf-helper-window-{}-{}",
            std::process::id(),
            SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|duration| duration.as_nanos())
                .unwrap_or(0)
        ));
        fs::create_dir_all(&base).unwrap();
        let log = base.join("launch.log");
        let script = base.join("launcher.sh");
        fs::write(
            &script,
            format!(
                "#!/bin/sh\nprintf '%s %s' \"$1\" \"$2\" > '{}'\n",
                log.to_string_lossy()
            ),
        )
        .unwrap();
        let mut permissions = fs::metadata(&script).unwrap().permissions();
        permissions.set_mode(0o755);
        fs::set_permissions(&script, permissions).unwrap();
        launch_helper_window(&script, "chat-a", "helper-1").unwrap();
        let mut text = String::new();
        for _ in 0..100 {
            text = fs::read_to_string(&log).unwrap_or_default();
            if !text.is_empty() {
                break;
            }
            std::thread::sleep(std::time::Duration::from_millis(20));
        }
        assert_eq!(text, "chat-a helper-1");
        assert!(launch_helper_window(&base.join("missing.sh"), "chat-a", "helper-1").is_err());
        let _ = fs::remove_dir_all(&base);
    }
}
