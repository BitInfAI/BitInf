//! `bitinf connection`: save, list, show and validate offline
//! connection records. Records store only an endpoint, a path prefix and the
//! *name* of an environment variable; no credential value is read, written, or
//! printed, and no network request is made.
//!
//! Reference: legacy `4f07a6b18` `legacy_cli/connections.py`
//! (`_name`, `_validate`, `load`, `list_connections`, `create`) and the
//! `connection` grammar in `legacy_cli/monitor_commands.py`.

use std::fs::{self, OpenOptions};
use std::io::{self, Write};
use std::path::{Path, PathBuf};
use std::process::ExitCode;

use bitinf_control::discovery::{self, Platform};
use clap::{Args, Subcommand};
use serde_json::{json, Value};

use crate::a5_common::{
    connection_dir, finish_ok, is_path_like, json_compact, validate_name, CmdError, CmdResult,
    OutputFormat, SCHEMA_VERSION,
};

const MAX_BYTES: usize = 4096;
const MAX_RECORDS: usize = 100;

/// Arguments for `bitinf connection` .
#[derive(Debug, Args)]
#[command(
    after_help = "Offline only: stores an endpoint and a credential environment-variable name. No credential value is read, written, or printed, and no network request is made."
)]
pub struct ConnectionArgs {
    #[command(subcommand)]
    command: ConnectionCommand,
}

#[derive(Debug, Subcommand)]
enum ConnectionCommand {
    /// Save a named server endpoint; credentials stay as an environment name
    #[command(alias = "save")]
    Create(ConnectionCreateArgs),
    /// List saved connections (without credential values)
    List(ConnectionListArgs),
    /// Show one saved connection by name
    Show(ConnectionShowArgs),
    /// Validate a saved connection name or an explicit connection JSON file
    Validate(ConnectionValidateArgs),
}

#[derive(Debug, Args)]
struct ConnectionCreateArgs {
    /// Connection name
    name: String,
    /// Server root (http only for local endpoints; remote endpoints need https)
    #[arg(long)]
    url: String,
    /// Reverse-proxy path prefix, e.g. /legacy
    #[arg(long, default_value = "")]
    prefix: String,
    /// Environment variable that will hold the credential
    #[arg(long, default_value_t = crate::a5_common::legacy_env("TELEMETRY_KEY"))]
    credential_env: String,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

#[derive(Debug, Args)]
struct ConnectionListArgs {
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

#[derive(Debug, Args)]
struct ConnectionShowArgs {
    /// Saved connection name
    name: String,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

#[derive(Debug, Args)]
struct ConnectionValidateArgs {
    /// Saved connection name or explicit .json path
    reference: String,
    /// Output format
    #[arg(long, value_enum, default_value_t = OutputFormat::Human)]
    output: OutputFormat,
}

#[derive(Debug, Clone, PartialEq, Eq)]
struct Connection {
    id: String,
    url: String,
    prefix: String,
    credential_env: String,
}

impl Connection {
    fn to_value(&self) -> Value {
        json!({
            "schema_version": 1,
            "id": self.id,
            "url": self.url,
            "prefix": self.prefix,
            "credential_env": self.credential_env,
        })
    }

    fn canonical_bytes(&self) -> CmdResult<Vec<u8>> {
        let mut bytes = serde_json::to_vec_pretty(&self.to_value())
            .map_err(|error| CmdError::new(2, format!("could not encode connection: {error}")))?;
        bytes.push(b'\n');
        if bytes.len() > MAX_BYTES {
            return Err(CmdError::data("connection record exceeds 4 KiB"));
        }
        Ok(bytes)
    }
}

fn revision(bytes: &[u8]) -> String {
    bitinf_control::feed_fetch::sha256_hex(bytes)[..16].to_string()
}

fn credential_env(value: &str) -> CmdResult<String> {
    let mut bytes = value.bytes();
    let Some(first) = bytes.next() else {
        return Err(CmdError::input(
            "credential reference must be an ASCII environment variable name",
        ));
    };
    let valid_first = first.is_ascii_alphabetic() || first == b'_';
    if !valid_first
        || value.len() > 128
        || bytes.any(|byte| !(byte.is_ascii_alphanumeric() || byte == b'_'))
    {
        return Err(CmdError::input(
            "credential reference must be an ASCII environment variable name",
        ));
    }
    Ok(value.to_string())
}

fn prefix_path(value: &str) -> CmdResult<String> {
    if value.len() > 256 {
        return Err(CmdError::input(
            "connection prefix must be a short URL path",
        ));
    }
    if value.is_empty() || value == "/" {
        return Ok(String::new());
    }
    let mut parts = value.split('/');
    if parts.next() != Some("") {
        return Err(CmdError::input(
            "connection prefix must use simple /path segments without traversal",
        ));
    }
    let mut count = 0;
    for part in parts {
        count += 1;
        if part.is_empty()
            || matches!(part, "." | "..")
            || !part.bytes().all(|byte| {
                byte.is_ascii_alphanumeric() || matches!(byte, b'.' | b'_' | b'~' | b'-')
            })
        {
            return Err(CmdError::input(
                "connection prefix must use simple /path segments without traversal",
            ));
        }
    }
    if count == 0 {
        return Err(CmdError::input(
            "connection prefix must use simple /path segments without traversal",
        ));
    }
    Ok(value.to_string())
}

fn local_host(host: &str) -> bool {
    host == "localhost"
        || host.ends_with(".localhost")
        || host == "::1"
        || host
            .strip_prefix("127.")
            .is_some_and(|rest| !rest.is_empty() && rest.split('.').all(|part| !part.is_empty()))
}

fn parse_port(raw: &str) -> CmdResult<u16> {
    if raw.is_empty() || !raw.bytes().all(|byte| byte.is_ascii_digit()) {
        return Err(CmdError::input("invalid server port"));
    }
    raw.parse::<u16>()
        .map_err(|_| CmdError::input("invalid server port"))
}

/// `client.server_url`: canonical http(s) server root without credentials,
/// path, query or fragment. Remote plain-http endpoints are refused.
fn server_url(raw: &str) -> CmdResult<String> {
    if raw.is_empty()
        || raw.chars().any(|c| c.is_whitespace() || c.is_control())
        || raw.contains('?')
        || raw.contains('#')
        || raw.contains('\\')
    {
        return Err(CmdError::input(
            "URL must be an http(s) server root without query or fragment",
        ));
    }
    let Some((scheme_raw, rest)) = raw.split_once("://") else {
        return Err(CmdError::input(
            "URL must be an http(s) server root without embedded credentials",
        ));
    };
    let scheme = scheme_raw.to_ascii_lowercase();
    if scheme != "http" && scheme != "https" {
        return Err(CmdError::input(
            "URL must be an http(s) server root without embedded credentials",
        ));
    }
    if rest.is_empty() || rest.contains('@') {
        return Err(CmdError::input(
            "URL must be an http(s) server root without embedded credentials",
        ));
    }
    let authority = match rest.split_once('/') {
        Some((authority, "")) => authority,
        Some(_) => {
            return Err(CmdError::input(
                "URL must be the server root, without a path, query or fragment",
            ))
        }
        None => rest,
    };
    let (host, port) = if let Some(tail) = authority.strip_prefix('[') {
        let Some((host, after)) = tail.split_once(']') else {
            return Err(CmdError::input("invalid server host"));
        };
        let port = if after.is_empty() {
            None
        } else if let Some(raw_port) = after.strip_prefix(':') {
            Some(parse_port(raw_port)?)
        } else {
            return Err(CmdError::input("invalid server port"));
        };
        (host.to_string(), port)
    } else {
        if authority.contains('[') || authority.contains(']') {
            return Err(CmdError::input("invalid server host"));
        }
        match authority.rsplit_once(':') {
            Some((host, raw_port)) if !host.contains(':') => {
                (host.to_string(), Some(parse_port(raw_port)?))
            }
            Some(_) => return Err(CmdError::input("invalid server host")),
            None => (authority.to_string(), None),
        }
    };
    if host.is_empty() || host.chars().any(|c| c.is_whitespace()) {
        return Err(CmdError::input("invalid server host"));
    }
    let host = host.to_ascii_lowercase();
    if scheme != "https" && !local_host(&host) {
        return Err(CmdError::input(
            "remote monitoring requires HTTPS or a local SSH tunnel",
        ));
    }
    let authority = if host.contains(':') {
        format!("[{host}]")
    } else {
        host
    };
    let port = port.map(|port| format!(":{port}")).unwrap_or_default();
    Ok(format!("{scheme}://{authority}{port}"))
}

fn validate_connection(value: &Value, expected_name: Option<&str>) -> CmdResult<Connection> {
    let Some(object) = value.as_object() else {
        return Err(CmdError::data("connection has an unsupported schema"));
    };
    let keys: Vec<&str> = object.keys().map(String::as_str).collect();
    let mut sorted = keys.clone();
    sorted.sort_unstable();
    if sorted != ["credential_env", "id", "prefix", "schema_version", "url"] {
        return Err(CmdError::data("connection has an unsupported schema"));
    }
    if object["schema_version"].as_i64() != Some(1) || !object["schema_version"].is_i64() {
        return Err(CmdError::data(
            "connection has an unsupported schema version",
        ));
    }
    let Some(id) = object["id"].as_str() else {
        return Err(CmdError::data(
            "connection name must use lowercase a-z, 0-9, _ or - and start with a letter",
        ));
    };
    validate_name("connection", id).map_err(|error| CmdError::data(error.message))?;
    if let Some(expected) = expected_name {
        if id != expected {
            return Err(CmdError::data("connection ID does not match its filename"));
        }
    }
    let Some(raw_url) = object["url"].as_str() else {
        return Err(CmdError::data("connection URL must be a safe server root"));
    };
    let url = server_url(raw_url)
        .map_err(|_| CmdError::data("connection URL must be a safe server root"))?;
    let Some(raw_prefix) = object["prefix"].as_str() else {
        return Err(CmdError::data(
            "connection prefix must use simple /path segments without traversal",
        ));
    };
    let prefix = prefix_path(raw_prefix)?;
    let Some(raw_credential) = object["credential_env"].as_str() else {
        return Err(CmdError::data(
            "credential reference must be an ASCII environment variable name",
        ));
    };
    let credential =
        credential_env(raw_credential).map_err(|error| CmdError::data(error.message))?;
    if url != raw_url || prefix != raw_prefix {
        return Err(CmdError::data("connection URL or prefix is not canonical"));
    }
    Ok(Connection {
        id: id.to_string(),
        url,
        prefix,
        credential_env: credential,
    })
}

fn directory_is_owner_only(path: &Path) -> bool {
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        fs::symlink_metadata(path)
            .map(|meta| meta.is_dir() && meta.permissions().mode() & 0o077 == 0)
            .unwrap_or(false)
    }
    #[cfg(not(unix))]
    {
        fs::symlink_metadata(path)
            .map(|meta| meta.is_dir())
            .unwrap_or(false)
    }
}

fn checked_dir(platform: &Platform, create: bool) -> CmdResult<PathBuf> {
    let dir = connection_dir(platform)?;
    match fs::symlink_metadata(&dir) {
        Ok(meta) => {
            if meta.file_type().is_symlink() || !meta.is_dir() || !directory_is_owner_only(&dir) {
                return Err(CmdError::data("connection directory must be owner-only"));
            }
        }
        Err(error) if error.kind() == std::io::ErrorKind::NotFound => {
            if create {
                fs::create_dir_all(&dir).map_err(|error| {
                    CmdError::data(format!(
                        "could not create connection directory {}: {error}",
                        dir.display()
                    ))
                })?;
                #[cfg(unix)]
                {
                    use std::os::unix::fs::PermissionsExt;
                    fs::set_permissions(&dir, fs::Permissions::from_mode(0o700)).map_err(
                        |error| {
                            CmdError::data(format!(
                                "could not protect connection directory {}: {error}",
                                dir.display()
                            ))
                        },
                    )?;
                }
            }
        }
        Err(error) => {
            return Err(CmdError::data(format!(
                "could not inspect connection directory {}: {error}",
                dir.display()
            )))
        }
    }
    Ok(dir)
}

fn private_file_ok(path: &Path) -> bool {
    let Ok(meta) = fs::symlink_metadata(path) else {
        return false;
    };
    if meta.file_type().is_symlink() || !meta.is_file() || meta.len() as usize > MAX_BYTES {
        return false;
    }
    #[cfg(unix)]
    {
        use std::os::unix::fs::PermissionsExt;
        if meta.permissions().mode() & 0o077 != 0 {
            return false;
        }
    }
    true
}

fn parse_connection_bytes(
    bytes: &[u8],
    expected_name: Option<&str>,
) -> CmdResult<(Connection, String)> {
    if bytes.len() > MAX_BYTES {
        return Err(CmdError::data(
            "connection file must be a private regular file under 4 KiB",
        ));
    }
    let raw =
        std::str::from_utf8(bytes).map_err(|_| CmdError::data("connection file is unreadable"))?;
    let text = raw.strip_prefix('\u{feff}').unwrap_or(raw);
    let value: Value = serde_json::from_str(text)
        .map_err(|_| CmdError::data("connection file has invalid values"))?;
    let connection = validate_connection(&value, expected_name)
        .map_err(|_| CmdError::data("connection file has invalid values"))?;
    Ok((connection, revision(bytes)))
}

fn load_saved(platform: &Platform, name: &str) -> CmdResult<(PathBuf, Connection, String)> {
    validate_name("connection", name)?;
    let dir = checked_dir(platform, false)?;
    let path = dir.join(format!("{name}.json"));
    let meta = fs::symlink_metadata(&path).map_err(|_| {
        CmdError::data(format!(
            "connection {name:?} is not saved; use bitinf connection create"
        ))
    })?;
    if !private_file_ok(&path)
        || meta.file_type().is_symlink()
        || !meta.is_file()
        || meta.len() as usize > MAX_BYTES
    {
        return Err(CmdError::data(
            "connection file must be a private regular file under 4 KiB",
        ));
    }
    let bytes = fs::read(&path).map_err(|_| CmdError::data("connection file is unreadable"))?;
    let (connection, revision) = parse_connection_bytes(&bytes, Some(name))?;
    Ok((path, connection, revision))
}

fn render_connection(connection: &Connection, revision: &str) -> String {
    format!(
        "id: {}\nURL: {}\nPrefix: {}\nCredential env: {}\nRevision: {}",
        connection.id,
        connection.url,
        if connection.prefix.is_empty() {
            "<none>"
        } else {
            &connection.prefix
        },
        connection.credential_env,
        revision
    )
}

fn list_services(platform: &Platform) -> CmdResult<Value> {
    let dir = connection_dir(platform)?;
    if fs::symlink_metadata(&dir).is_err() {
        let mut report = json!({
            "schema_version": SCHEMA_VERSION,
            "ok": true,
            "connection_dir": dir.to_string_lossy(),
            "connections": [],
        });
        report["count"] = json!(0);
        return Ok(report);
    }
    let _ = checked_dir(platform, false)?;
    let mut names = Vec::new();
    for entry in fs::read_dir(&dir)
        .map_err(|error| CmdError::data(format!("could not read connection directory: {error}")))?
        .flatten()
    {
        let path = entry.path();
        if path.extension().and_then(|ext| ext.to_str()) != Some("json") {
            continue;
        }
        let Some(stem) = path.file_stem().and_then(|stem| stem.to_str()) else {
            continue;
        };
        if crate::a5_common::valid_name(stem) {
            names.push(stem.to_string());
        }
    }
    names.sort();
    if names.len() > MAX_RECORDS {
        return Err(CmdError::data(
            "more than 100 connection records need inspection",
        ));
    }
    let mut rows = Vec::new();
    for name in names {
        match load_saved(platform, &name) {
            Ok((_path, connection, revision)) => rows.push(json!({
                "id": connection.id,
                "url": connection.url,
                "prefix": connection.prefix,
                "credential_env": connection.credential_env,
                "revision": revision,
            })),
            Err(error) => rows.push(json!({"id": name, "error": error.message})),
        }
    }
    Ok(json!({
        "schema_version": SCHEMA_VERSION,
        "ok": true,
        "connection_dir": dir.to_string_lossy(),
        "count": rows.len(),
        "connections": rows,
    }))
}

fn execute_connection<W: Write, E: Write>(
    platform: &Platform,
    args: ConnectionArgs,
    stdout: &mut W,
    stderr: &mut E,
) -> u8 {
    match args.command {
        ConnectionCommand::Create(create) => {
            let output = create.output;
            let result = (|| -> CmdResult<String> {
                validate_name("connection", &create.name)?;
                let url = server_url(&create.url)?;
                let prefix = prefix_path(&create.prefix)?;
                let env = credential_env(&create.credential_env)?;
                let connection = Connection {
                    id: create.name.clone(),
                    url,
                    prefix,
                    credential_env: env,
                };
                let data = connection.canonical_bytes()?;
                let dir = checked_dir(platform, true)?;
                let path = dir.join(format!("{}.json", connection.id));
                let mut options = OpenOptions::new();
                options.write(true).create_new(true);
                #[cfg(unix)]
                {
                    use std::os::unix::fs::OpenOptionsExt;
                    options.mode(0o600);
                }
                let mut file = options.open(&path).map_err(|error| {
                    if error.kind() == std::io::ErrorKind::AlreadyExists {
                        CmdError::input(format!("connection {:?} already exists", connection.id))
                    } else {
                        CmdError::data(format!("could not save connection: {error}"))
                    }
                })?;
                if let Err(error) = file.write_all(&data).and_then(|_| file.sync_all()) {
                    let _ = fs::remove_file(&path);
                    return Err(CmdError::data(format!(
                        "could not save connection: {error}"
                    )));
                }
                let revision = revision(&data);
                match output {
                    OutputFormat::Json => json_compact(&json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": true,
                        "path": path.to_string_lossy(),
                        "connection": connection.to_value(),
                        "revision": revision,
                    })),
                    OutputFormat::Human => Ok(format!(
                        "Saved connection {} at revision {}\n{}",
                        connection.id,
                        revision,
                        render_connection(&connection, &revision)
                    )),
                }
            })();
            finish_ok(result, output, stdout, stderr)
        }
        ConnectionCommand::List(list) => {
            let output = list.output;
            let result = list_services(platform).and_then(|report| match output {
                OutputFormat::Json => json_compact(&report),
                OutputFormat::Human => {
                    let mut lines = Vec::new();
                    for row in report["connections"].as_array().into_iter().flatten() {
                        if let Some(error) = row.get("error").and_then(Value::as_str) {
                            lines.push(format!("{}  error: {error}", row["id"]));
                        } else {
                            lines.push(format!(
                                "{}  {}  prefix={}  credential_env={}  revision={}",
                                row["id"].as_str().unwrap_or(""),
                                row["url"].as_str().unwrap_or(""),
                                row["prefix"].as_str().unwrap_or(""),
                                row["credential_env"].as_str().unwrap_or(""),
                                row["revision"].as_str().unwrap_or(""),
                            ));
                        }
                    }
                    if lines.is_empty() {
                        lines.push("No saved connections".to_string());
                    }
                    Ok(lines.join("\n"))
                }
            });
            finish_ok(result, output, stdout, stderr)
        }
        ConnectionCommand::Show(show) => {
            let output = show.output;
            let result =
                load_saved(platform, &show.name).and_then(|(path, connection, revision)| {
                    match output {
                        OutputFormat::Json => json_compact(&json!({
                            "schema_version": SCHEMA_VERSION,
                            "ok": true,
                            "path": path.to_string_lossy(),
                            "connection": connection.to_value(),
                            "revision": revision,
                        })),
                        OutputFormat::Human => Ok(render_connection(&connection, &revision)),
                    }
                });
            finish_ok(result, output, stdout, stderr)
        }
        ConnectionCommand::Validate(validate) => {
            let output = validate.output;
            let result = (|| -> CmdResult<String> {
                let (path, connection, revision) = if is_path_like(&validate.reference) {
                    let path = discovery::expand_tilde(Path::new(&validate.reference), platform);
                    let meta = fs::symlink_metadata(&path).map_err(|error| {
                        CmdError::data(format!(
                            "could not inspect connection JSON {}: {error}",
                            path.display()
                        ))
                    })?;
                    if meta.file_type().is_symlink()
                        || !meta.is_file()
                        || meta.len() as usize > MAX_BYTES
                    {
                        return Err(CmdError::data(
                            "connection JSON must be a regular file under 4 KiB",
                        ));
                    }
                    let bytes = fs::read(&path).map_err(|error| {
                        CmdError::data(format!("could not read connection JSON: {error}"))
                    })?;
                    let (connection, revision) = parse_connection_bytes(&bytes, None)?;
                    (path, connection, revision)
                } else {
                    load_saved(platform, &validate.reference)?
                };
                match output {
                    OutputFormat::Json => json_compact(&json!({
                        "schema_version": SCHEMA_VERSION,
                        "ok": true,
                        "kind": "connection",
                        "path": path.to_string_lossy(),
                        "connection": connection.to_value(),
                        "revision": revision,
                    })),
                    OutputFormat::Human => Ok(format!(
                        "connection {}: valid\n{}",
                        validate.reference,
                        render_connection(&connection, &revision)
                    )),
                }
            })();
            finish_ok(result, output, stdout, stderr)
        }
    }
}

/// Run `bitinf connection` (alias `connect`).
pub fn run(args: ConnectionArgs) -> ExitCode {
    let platform = Platform::current();
    let stdout = io::stdout();
    let stderr = io::stderr();
    let mut stdout = stdout.lock();
    let mut stderr = stderr.lock();
    ExitCode::from(execute_connection(
        &platform,
        args,
        &mut stdout,
        &mut stderr,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use bitinf_control::discovery::EnvMap;
    use std::env;
    use std::process;
    use std::sync::atomic::{AtomicU64, Ordering};

    static NEXT: AtomicU64 = AtomicU64::new(0);

    struct TempDir(PathBuf);
    impl TempDir {
        fn new(label: &str) -> Self {
            let id = NEXT.fetch_add(1, Ordering::Relaxed);
            let path = env::temp_dir().join(format!(
                "bitinf-a5-connection-{label}-{}-{id}",
                process::id()
            ));
            let _ = fs::remove_dir_all(&path);
            fs::create_dir_all(&path).unwrap();
            Self(path)
        }
        fn path(&self) -> &Path {
            &self.0
        }
    }
    impl Drop for TempDir {
        fn drop(&mut self) {
            let _ = fs::remove_dir_all(&self.0);
        }
    }

    fn platform(connection_dir: &Path) -> Platform {
        let mut env = EnvMap::new();
        env.insert(
            crate::a5_common::legacy_env("CONNECTION_DIR"),
            connection_dir.to_string_lossy().into_owned(),
        );
        Platform::new(false, "/home/fixture", env)
    }

    fn run_connection(platform: &Platform, args: ConnectionArgs) -> (u8, String, String) {
        let mut stdout = Vec::new();
        let mut stderr = Vec::new();
        let code = execute_connection(platform, args, &mut stdout, &mut stderr);
        (
            code,
            String::from_utf8(stdout).unwrap(),
            String::from_utf8(stderr).unwrap(),
        )
    }

    #[test]
    fn create_list_show_validate_round_trip_uses_owner_only_files() {
        let temp = TempDir::new("roundtrip");
        let dir = temp.path().join("connections");
        let platform = platform(&dir);

        let (code, stdout, stderr) = run_connection(
            &platform,
            ConnectionArgs {
                command: ConnectionCommand::Create(ConnectionCreateArgs {
                    name: "lab".into(),
                    url: "http://127.0.0.1:8095/".into(),
                    prefix: format!("/{}", crate::a5_common::legacy_name()),
                    credential_env: crate::a5_common::legacy_env("TELEMETRY_KEY"),
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 0, "stderr: {stderr}");
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["connection"]["url"], "http://127.0.0.1:8095");
        assert_eq!(
            value["connection"]["prefix"],
            format!("/{}", crate::a5_common::legacy_name())
        );
        assert_eq!(
            value["connection"]["credential_env"],
            crate::a5_common::legacy_env("TELEMETRY_KEY")
        );
        let path = dir.join("lab.json");
        assert!(path.is_file());
        #[cfg(unix)]
        {
            use std::os::unix::fs::PermissionsExt;
            assert_eq!(
                fs::metadata(&path).unwrap().permissions().mode() & 0o777,
                0o600
            );
            assert_eq!(
                fs::metadata(&dir).unwrap().permissions().mode() & 0o777,
                0o700
            );
        }

        let (code, stdout, _stderr) = run_connection(
            &platform,
            ConnectionArgs {
                command: ConnectionCommand::List(ConnectionListArgs {
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 0);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["count"], 1);
        assert_eq!(value["connections"][0]["id"], "lab");

        let (code, stdout, _stderr) = run_connection(
            &platform,
            ConnectionArgs {
                command: ConnectionCommand::Show(ConnectionShowArgs {
                    name: "lab".into(),
                    output: OutputFormat::Human,
                }),
            },
        );
        assert_eq!(code, 0);
        assert!(stdout.contains("URL: http://127.0.0.1:8095"));
        assert!(!stdout.contains("SECRET"));

        let (code, stdout, _stderr) = run_connection(
            &platform,
            ConnectionArgs {
                command: ConnectionCommand::Validate(ConnectionValidateArgs {
                    reference: path.to_string_lossy().into_owned(),
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 0);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], true);
        assert_eq!(value["connection"]["id"], "lab");
    }

    #[test]
    fn unsafe_and_noncanonical_connection_records_are_rejected() {
        let temp = TempDir::new("invalid");
        let platform = platform(&temp.path().join("connections"));
        let (code, stdout, _stderr) = run_connection(
            &platform,
            ConnectionArgs {
                command: ConnectionCommand::Create(ConnectionCreateArgs {
                    name: "remote".into(),
                    url: "http://example.test:8095".into(),
                    prefix: String::new(),
                    credential_env: crate::a5_common::legacy_env("TELEMETRY_KEY"),
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 2);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert!(value["error"]["message"]
            .as_str()
            .unwrap()
            .contains("requires HTTPS"));

        let bad = temp.path().join("bad.json");
        fs::write(
            &bad,
            r#"{"schema_version":1,"id":"bad","url":"https://user:pass@example.test","prefix":"","credential_env":"KEY"}"#,
        )
        .unwrap();
        let (code, stdout, _stderr) = run_connection(
            &platform,
            ConnectionArgs {
                command: ConnectionCommand::Validate(ConnectionValidateArgs {
                    reference: bad.to_string_lossy().into_owned(),
                    output: OutputFormat::Json,
                }),
            },
        );
        assert_eq!(code, 5);
        let value: Value = serde_json::from_str(&stdout).unwrap();
        assert_eq!(value["ok"], false);
    }

    #[test]
    fn duplicate_create_is_refused_without_overwriting() {
        let temp = TempDir::new("duplicate");
        let platform = platform(&temp.path().join("connections"));
        let args = |output| ConnectionArgs {
            command: ConnectionCommand::Create(ConnectionCreateArgs {
                name: "lab".into(),
                url: "http://127.0.0.1:8095".into(),
                prefix: String::new(),
                credential_env: "KEY".into(),
                output,
            }),
        };
        let (code, _, _) = run_connection(&platform, args(OutputFormat::Human));
        assert_eq!(code, 0);
        let (code, _, stderr) = run_connection(&platform, args(OutputFormat::Human));
        assert_eq!(code, 2);
        assert!(stderr.contains("already exists"));
    }
}
