//! Multi-file download queue and worker orchestration.
//!
//! This is the queue slice of Upstream's `download_service.py` (baseline `4f07a6b18`):
//! items keep a visible state (`queued`, `running`, `paused`, `done`, `failed`,
//! `cancelled`), a pause or cancel stops the item's worker and keeps the `.part` file so a
//! later resume continues where it stopped, and a failed item stays on the list with its
//! error until it is retried. Upstream's persistent `queue.json`/separate worker process is
//! replaced here by an in-memory queue plus a fixed pool of async worker tasks; the
//! JSON-lines child-process protocol is unnecessary because [`Downloader`] already reports
//! progress and cooperatively cancels through [`Downloader::download`].
//!
//! Semantics carried over from Upstream:
//!
//! - A queued item may be paused, cancelled or resumed immediately.
//! - Pausing or cancelling a running item cancels its [`CancellationToken`]; the item's
//!   state changes once the worker has actually stopped, and [`DownloadQueue::pause`] /
//!   [`DownloadQueue::cancel`] wait for that acknowledgement before returning. This keeps a
//!   resume from racing a worker that is still writing.
//! - `failed`, `paused` and `cancelled` items can be resumed (requeued); `retry` accepts a
//!   failed item only. A requeued item starts with a fresh token and the downloader resumes
//!   from the retained `.part`.
//! - A successful download wins over a pause/cancel request that raced with its completion:
//!   the item is reported `done` and the complete destination is never fetched again.
//! - Retries of one network failure are [`Downloader`]'s job (`DownloadConfig`); the queue
//!   exposes the resulting attempt count and propagates the final error to the item.
//! - [`DownloadQueue::shutdown`] stops running items as `paused` (their `.part` stays),
//!   leaves queued items queued, waits for every worker to exit and rejects new work.
//!
//! Construction spawns worker tasks and therefore needs a Tokio runtime.

use crate::downloader::{
    CancellationToken, DownloadEvent, DownloadOutcome, DownloadRequest, Downloader, DownloaderError,
};
use std::fmt;
use std::path::PathBuf;
use std::sync::{Arc, Mutex, Weak};
use tokio::sync::Notify;
use tokio::task::JoinHandle;

/// Default number of items downloaded at the same time.
pub const DEFAULT_MAX_WORKERS: usize = 2;

/// A snapshot of one queued download.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum QueueStatus {
    Queued,
    Running,
    Paused,
    Done,
    Failed,
    Cancelled,
}

impl QueueStatus {
    #[must_use]
    pub fn is_finished(self) -> bool {
        matches!(
            self,
            Self::Done | Self::Failed | Self::Cancelled | Self::Paused
        )
    }
}

impl fmt::Display for QueueStatus {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        let name = match self {
            Self::Queued => "queued",
            Self::Running => "running",
            Self::Paused => "paused",
            Self::Done => "done",
            Self::Failed => "failed",
            Self::Cancelled => "cancelled",
        };
        formatter.write_str(name)
    }
}

/// The queue's view of one download, safe to hand to a progress callback.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct DownloadSnapshot {
    pub id: u64,
    pub url: String,
    pub file_name: String,
    /// Filled in when the downloader starts; `None` before that (or when the request is
    /// rejected before any transfer).
    pub destination: Option<PathBuf>,
    pub status: QueueStatus,
    pub downloaded_bytes: u64,
    pub total_bytes: Option<u64>,
    /// HTTP requests made by the last finished attempt (0 while running/never run).
    pub attempts: usize,
    pub error: Option<String>,
}

/// A consistent snapshot of the whole queue, delivered to the progress callback after every
/// visible change (state transition or progress event).
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct QueueSnapshot {
    /// Items in insertion order.
    pub items: Vec<DownloadSnapshot>,
    /// Items that are queued, running or paused (Upstream's `active` count).
    pub active: usize,
}

/// Queue-wide settings.
#[derive(Debug, Clone)]
pub struct DownloadQueueConfig {
    /// Maximum number of items running at once. Zero is treated as one.
    pub max_workers: usize,
}

impl Default for DownloadQueueConfig {
    fn default() -> Self {
        Self {
            max_workers: DEFAULT_MAX_WORKERS,
        }
    }
}

/// Why a queue operation was rejected.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum QueueError {
    /// The queue has been shut down and accepts no new work.
    Shutdown,
    NotFound(u64),
    /// The item is in a state that does not allow this operation (for example resuming a
    /// running or finished download).
    InvalidTransition {
        id: u64,
        status: QueueStatus,
    },
}

impl fmt::Display for QueueError {
    fn fmt(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Shutdown => formatter.write_str("download queue is shut down"),
            Self::NotFound(id) => write!(formatter, "download {id} was not found"),
            Self::InvalidTransition { id, status } => {
                write!(
                    formatter,
                    "download {id} is {status} and cannot make that change"
                )
            }
        }
    }
}

impl std::error::Error for QueueError {}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum StopRequest {
    Pause,
    Cancel,
}

struct QueueItem {
    id: u64,
    request: DownloadRequest,
    status: QueueStatus,
    destination: Option<PathBuf>,
    downloaded_bytes: u64,
    total_bytes: Option<u64>,
    attempts: usize,
    error: Option<String>,
    /// Token of the worker currently running this item.
    token: Option<CancellationToken>,
    /// Stop requested while the worker is running; read by the worker when it returns.
    want: Option<StopRequest>,
    running: bool,
}

impl QueueItem {
    fn new(id: u64, request: DownloadRequest) -> Self {
        let total_bytes = (request.file.bytes > 0).then_some(request.file.bytes);
        Self {
            id,
            request,
            status: QueueStatus::Queued,
            destination: None,
            downloaded_bytes: 0,
            total_bytes,
            attempts: 0,
            error: None,
            token: None,
            want: None,
            running: false,
        }
    }

    fn snapshot(&self) -> DownloadSnapshot {
        DownloadSnapshot {
            id: self.id,
            url: self.request.url.clone(),
            file_name: self.request.file.name.clone(),
            destination: self.destination.clone(),
            status: self.status,
            downloaded_bytes: self.downloaded_bytes,
            total_bytes: self.total_bytes,
            attempts: self.attempts,
            error: self.error.clone(),
        }
    }
}

struct QueueState {
    items: Vec<QueueItem>,
    next_id: u64,
    shutdown: bool,
}

type ProgressCallback = dyn Fn(&QueueSnapshot) + Send + Sync;

struct Job {
    queue: Arc<DownloadQueue>,
    id: u64,
    request: DownloadRequest,
    token: CancellationToken,
}

/// An in-memory download queue driven by a fixed pool of Tokio worker tasks.
pub struct DownloadQueue {
    state: Mutex<QueueState>,
    downloader: Downloader,
    on_progress: Box<ProgressCallback>,
    /// Wakes idle workers when work is queued.
    work: Arc<Notify>,
    /// Wakes callers waiting for an item's state to change.
    changed: Arc<Notify>,
    workers: Mutex<Vec<JoinHandle<()>>>,
}

impl DownloadQueue {
    /// Build a queue, start `max_workers` workers and return the shared handle.
    ///
    /// `on_progress` runs synchronously on the task that changed the queue (a worker task
    /// for transfer events, the caller's task for queue commands); keep it quick.
    pub fn new(
        config: DownloadQueueConfig,
        downloader: Downloader,
        on_progress: impl Fn(&QueueSnapshot) + Send + Sync + 'static,
    ) -> Arc<Self> {
        let queue = Arc::new(Self {
            state: Mutex::new(QueueState {
                items: Vec::new(),
                next_id: 1,
                shutdown: false,
            }),
            downloader,
            on_progress: Box::new(on_progress),
            work: Arc::new(Notify::new()),
            changed: Arc::new(Notify::new()),
            workers: Mutex::new(Vec::new()),
        });
        let workers = config.max_workers.max(1);
        let mut handles = queue.workers.lock().unwrap();
        for _ in 0..workers {
            handles.push(tokio::spawn(worker_loop(Arc::downgrade(&queue))));
        }
        drop(handles);
        queue
    }

    /// Queue one file. Returns its id; worker tasks may pick it up immediately.
    pub fn add(&self, request: DownloadRequest) -> Result<u64, QueueError> {
        let id = {
            let mut state = self.state.lock().unwrap();
            if state.shutdown {
                return Err(QueueError::Shutdown);
            }
            let id = state.next_id;
            state.next_id += 1;
            state.items.push(QueueItem::new(id, request));
            id
        };
        self.emit();
        self.work.notify_waiters();
        Ok(id)
    }

    /// Current state of one item.
    #[must_use]
    pub fn item(&self, id: u64) -> Option<DownloadSnapshot> {
        let state = self.state.lock().unwrap();
        state
            .items
            .iter()
            .find(|item| item.id == id)
            .map(QueueItem::snapshot)
    }

    /// Consistent snapshot of the whole queue.
    #[must_use]
    pub fn snapshot(&self) -> QueueSnapshot {
        let state = self.state.lock().unwrap();
        snapshot_of(&state)
    }

    /// Wait until `predicate` holds for item `id`. Wakes on every queue change; callers
    /// normally wrap this in a timeout.
    pub async fn wait_for<F>(&self, id: u64, predicate: F) -> Result<DownloadSnapshot, QueueError>
    where
        F: Fn(&DownloadSnapshot) -> bool,
    {
        loop {
            let notified = self.changed.notified();
            tokio::pin!(notified);
            notified.as_mut().enable();
            match self.item(id) {
                Some(snapshot) if predicate(&snapshot) => return Ok(snapshot),
                Some(_) => {}
                None => return Err(QueueError::NotFound(id)),
            }
            notified.await;
        }
    }

    /// Wait until item `id` has one of `statuses`.
    pub async fn wait_for_status(
        &self,
        id: u64,
        statuses: &[QueueStatus],
    ) -> Result<DownloadSnapshot, QueueError> {
        self.wait_for(id, |snapshot| statuses.contains(&snapshot.status))
            .await
    }

    /// Pause one item. A queued item is paused immediately; a running item is paused once
    /// its downloader has stopped. `.part` is kept either way.
    pub async fn pause(&self, id: u64) -> Result<DownloadSnapshot, QueueError> {
        let wait = {
            let mut state = self.state.lock().unwrap();
            let item = state
                .items
                .iter_mut()
                .find(|item| item.id == id)
                .ok_or(QueueError::NotFound(id))?;
            match item.status {
                QueueStatus::Queued => {
                    item.status = QueueStatus::Paused;
                    let snapshot = item.snapshot();
                    drop(state);
                    self.emit();
                    return Ok(snapshot);
                }
                QueueStatus::Running => {
                    if let Some(token) = &item.token {
                        token.cancel();
                    }
                    if item.want.is_none() {
                        item.want = Some(StopRequest::Pause);
                    }
                    item.running
                }
                status => {
                    return Err(QueueError::InvalidTransition { id, status });
                }
            }
        };
        if wait {
            let snapshot = self
                .wait_for(id, |snapshot| snapshot.status != QueueStatus::Running)
                .await?;
            return Ok(snapshot);
        }
        self.item(id).ok_or(QueueError::NotFound(id))
    }

    /// Cancel one item. A running item is cancelled once its downloader has stopped; the
    /// partial `.part` is kept, so a later `resume` continues the transfer.
    pub async fn cancel(&self, id: u64) -> Result<DownloadSnapshot, QueueError> {
        let wait = {
            let mut state = self.state.lock().unwrap();
            let item = state
                .items
                .iter_mut()
                .find(|item| item.id == id)
                .ok_or(QueueError::NotFound(id))?;
            match item.status {
                QueueStatus::Queued | QueueStatus::Paused => {
                    item.status = QueueStatus::Cancelled;
                    let snapshot = item.snapshot();
                    drop(state);
                    self.emit();
                    return Ok(snapshot);
                }
                QueueStatus::Running => {
                    if let Some(token) = &item.token {
                        token.cancel();
                    }
                    item.want = Some(StopRequest::Cancel);
                    item.running
                }
                status => {
                    return Err(QueueError::InvalidTransition { id, status });
                }
            }
        };
        if wait {
            let snapshot = self
                .wait_for(id, |snapshot| snapshot.status != QueueStatus::Running)
                .await?;
            return Ok(snapshot);
        }
        self.item(id).ok_or(QueueError::NotFound(id))
    }

    /// Requeue a paused, failed or cancelled item. The downloader resumes from `.part`.
    pub async fn resume(&self, id: u64) -> Result<DownloadSnapshot, QueueError> {
        self.requeue(
            id,
            &[
                QueueStatus::Paused,
                QueueStatus::Failed,
                QueueStatus::Cancelled,
            ],
        )
    }

    /// Requeue a failed item after its error has been inspected.
    pub async fn retry(&self, id: u64) -> Result<DownloadSnapshot, QueueError> {
        self.requeue(id, &[QueueStatus::Failed])
    }

    fn requeue(&self, id: u64, allowed: &[QueueStatus]) -> Result<DownloadSnapshot, QueueError> {
        let snapshot = {
            let mut state = self.state.lock().unwrap();
            if state.shutdown {
                return Err(QueueError::Shutdown);
            }
            let item = state
                .items
                .iter_mut()
                .find(|item| item.id == id)
                .ok_or(QueueError::NotFound(id))?;
            if item.running || !allowed.contains(&item.status) {
                return Err(QueueError::InvalidTransition {
                    id,
                    status: item.status,
                });
            }
            item.status = QueueStatus::Queued;
            item.want = None;
            item.token = None;
            item.error = None;
            item.attempts = 0;
            item.snapshot()
        };
        self.emit();
        self.work.notify_waiters();
        Ok(snapshot)
    }

    /// Stop accepting work, pause the items that are running, let queued items stay queued
    /// and wait for every worker to exit. Running items keep their `.part` and can be
    /// resumed by a future queue created over the same root.
    pub async fn shutdown(&self) -> QueueSnapshot {
        {
            let mut state = self.state.lock().unwrap();
            state.shutdown = true;
            for item in &mut state.items {
                if item.running {
                    if item.want.is_none() {
                        item.want = Some(StopRequest::Pause);
                    }
                    if let Some(token) = &item.token {
                        token.cancel();
                    }
                }
            }
        }
        self.work.notify_waiters();
        let workers = std::mem::take(&mut *self.workers.lock().unwrap());
        for worker in workers {
            let _ = worker.await;
        }
        let snapshot = self.snapshot();
        self.emit();
        snapshot
    }

    fn emit(&self) {
        let snapshot = self.snapshot();
        self.changed.notify_waiters();
        (self.on_progress)(&snapshot);
    }

    fn apply_event(&self, id: u64, event: DownloadEvent) {
        {
            let mut state = self.state.lock().unwrap();
            if let Some(item) = state.items.iter_mut().find(|item| item.id == id) {
                match event {
                    DownloadEvent::Started {
                        destination,
                        resume_offset,
                        expected_total,
                        ..
                    } => {
                        item.destination = Some(destination);
                        item.downloaded_bytes = resume_offset;
                        if expected_total.is_some() {
                            item.total_bytes = expected_total;
                        }
                    }
                    DownloadEvent::Progress {
                        downloaded,
                        total_bytes,
                    } => {
                        item.downloaded_bytes = downloaded;
                        if total_bytes.is_some() {
                            item.total_bytes = total_bytes;
                        }
                    }
                    DownloadEvent::Verifying { bytes, .. } => {
                        item.downloaded_bytes = bytes;
                    }
                    DownloadEvent::Finished { bytes, .. } => {
                        item.downloaded_bytes = bytes;
                        item.total_bytes = Some(bytes);
                    }
                }
            }
        }
        self.emit();
    }

    fn finish_job(&self, id: u64, result: Result<DownloadOutcome, DownloaderError>) {
        {
            let mut state = self.state.lock().unwrap();
            let Some(item) = state.items.iter_mut().find(|item| item.id == id) else {
                return;
            };
            item.running = false;
            item.token = None;
            let want = item.want.take();
            match result {
                Ok(outcome) => {
                    item.status = QueueStatus::Done;
                    item.error = None;
                    item.attempts = outcome.attempts;
                    item.downloaded_bytes = outcome.bytes;
                    item.total_bytes = Some(outcome.bytes);
                }
                Err(_) if want == Some(StopRequest::Cancel) => {
                    item.status = QueueStatus::Cancelled;
                    item.error = None;
                }
                Err(_) if want == Some(StopRequest::Pause) => {
                    item.status = QueueStatus::Paused;
                    item.error = None;
                }
                Err(DownloaderError::Cancelled) => {
                    item.status = QueueStatus::Paused;
                    item.error = None;
                }
                Err(error) => {
                    item.status = QueueStatus::Failed;
                    item.attempts = match &error {
                        DownloaderError::RetriesExhausted { attempts, .. } => *attempts,
                        _ => item.attempts.max(1),
                    };
                    item.error = Some(error.to_string());
                }
            }
        }
        self.emit();
    }
}

impl Drop for DownloadQueue {
    fn drop(&mut self) {
        // Idle workers only hold a Weak handle; wake them so they observe the dropped
        // queue and exit instead of waiting on a Notify nobody will signal.
        if let Ok(mut state) = self.state.lock() {
            state.shutdown = true;
            for item in &mut state.items {
                if item.running {
                    if item.want.is_none() {
                        item.want = Some(StopRequest::Pause);
                    }
                    if let Some(token) = &item.token {
                        token.cancel();
                    }
                }
            }
        }
        self.work.notify_waiters();
    }
}

fn snapshot_of(state: &QueueState) -> QueueSnapshot {
    let items: Vec<DownloadSnapshot> = state.items.iter().map(QueueItem::snapshot).collect();
    let active = items
        .iter()
        .filter(|item| {
            matches!(
                item.status,
                QueueStatus::Queued | QueueStatus::Running | QueueStatus::Paused
            )
        })
        .count();
    QueueSnapshot { items, active }
}

async fn worker_loop(weak: Weak<DownloadQueue>) {
    loop {
        let Some(Job {
            queue,
            id,
            request,
            token,
        }) = next_job(&weak).await
        else {
            return;
        };
        let downloader = queue.downloader.clone();
        let events = Arc::clone(&queue);
        let result = downloader
            .download(request, &token, move |event| events.apply_event(id, event))
            .await;
        queue.finish_job(id, result);
        // This worker is free again; notify in case another worker took its place waiting.
        queue.work.notify_waiters();
    }
}

async fn next_job(weak: &Weak<DownloadQueue>) -> Option<Job> {
    loop {
        let queue = weak.upgrade()?;
        let work = Arc::clone(&queue.work);
        let notified = work.notified();
        tokio::pin!(notified);
        // Register before checking so a `add`/`resume` between the check and the await is
        // not lost.
        notified.as_mut().enable();
        {
            let mut state = queue.state.lock().unwrap();
            if state.shutdown {
                return None;
            }
            let position = state
                .items
                .iter()
                .position(|item| item.status == QueueStatus::Queued && !item.running);
            if let Some(index) = position {
                let job = {
                    let item = &mut state.items[index];
                    item.status = QueueStatus::Running;
                    item.running = true;
                    item.want = None;
                    item.error = None;
                    item.attempts = 0;
                    let token = CancellationToken::new();
                    item.token = Some(token.clone());
                    Job {
                        queue: Arc::clone(&queue),
                        id: item.id,
                        request: item.request.clone(),
                        token,
                    }
                };
                drop(state);
                queue.emit();
                return Some(job);
            }
        }
        drop(queue);
        notified.await;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::download::FileSpec;
    use crate::downloader::DownloadConfig;
    use sha2::{Digest, Sha256};
    use std::collections::HashMap;
    use std::path::Path;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::time::Duration;
    use tokio::io::{AsyncReadExt, AsyncWriteExt};
    use tokio::net::{TcpListener, TcpStream};
    use tokio::task::JoinHandle;

    fn sha_hex(bytes: &[u8]) -> String {
        Sha256::digest(bytes)
            .iter()
            .map(|byte| format!("{byte:02x}"))
            .collect()
    }

    fn file(name: &str, bytes: &[u8]) -> FileSpec {
        FileSpec {
            name: name.to_string(),
            to: None,
            bytes: bytes.len() as u64,
            sha256: Some(sha_hex(bytes)),
            alt_sha256: Vec::new(),
            key: None,
            role: None,
        }
    }

    fn test_downloader(max_retries: usize) -> Downloader {
        let client = reqwest::Client::builder().no_proxy().build().unwrap();
        Downloader::from_client(
            client,
            DownloadConfig {
                max_retries,
                retry_backoff: Duration::from_millis(10),
                max_retry_backoff: Duration::from_millis(50),
                connect_timeout: Duration::from_secs(2),
                idle_timeout: Duration::from_secs(2),
            },
        )
    }

    fn queue(max_workers: usize, max_retries: usize) -> Arc<DownloadQueue> {
        DownloadQueue::new(
            DownloadQueueConfig { max_workers },
            test_downloader(max_retries),
            |_| {},
        )
    }

    fn request(
        server: &MockServer,
        path: &str,
        root: &Path,
        name: &str,
        bytes: &[u8],
    ) -> DownloadRequest {
        DownloadRequest::new(server.url(path), root, file(name, bytes))
    }

    fn test_timeout() -> Duration {
        Duration::from_secs(10)
    }

    #[derive(Clone)]
    struct MockConfig {
        chunk_size: usize,
        chunk_delay: Duration,
        hold: Duration,
        fail_first: usize,
    }

    impl Default for MockConfig {
        fn default() -> Self {
            Self {
                chunk_size: 0,
                chunk_delay: Duration::ZERO,
                hold: Duration::ZERO,
                fail_first: 0,
            }
        }
    }

    struct MockState {
        routes: HashMap<String, Vec<u8>>,
        config: MockConfig,
        requests: Mutex<Vec<(String, Option<String>)>>,
        active: AtomicUsize,
        max_active: AtomicUsize,
        failures_left: AtomicUsize,
    }

    struct MockServer {
        base: String,
        state: Arc<MockState>,
        task: JoinHandle<()>,
    }

    impl Drop for MockServer {
        fn drop(&mut self) {
            self.task.abort();
        }
    }

    impl MockServer {
        async fn start(routes: &[(&str, &[u8])], config: MockConfig) -> Self {
            let listener = TcpListener::bind(("127.0.0.1", 0)).await.unwrap();
            let address = listener.local_addr().unwrap();
            let state = Arc::new(MockState {
                routes: routes
                    .iter()
                    .map(|(path, body)| (path.to_string(), body.to_vec()))
                    .collect(),
                failures_left: AtomicUsize::new(config.fail_first),
                config,
                requests: Mutex::new(Vec::new()),
                active: AtomicUsize::new(0),
                max_active: AtomicUsize::new(0),
            });
            let task = {
                let state = Arc::clone(&state);
                tokio::spawn(async move {
                    loop {
                        let Ok((stream, _)) = listener.accept().await else {
                            break;
                        };
                        let state = Arc::clone(&state);
                        tokio::spawn(async move {
                            handle_mock(stream, state).await;
                        });
                    }
                })
            };
            Self {
                base: format!("http://{address}"),
                state,
                task,
            }
        }

        fn url(&self, path: &str) -> String {
            format!("{}{}", self.base, path)
        }

        fn requests(&self) -> Vec<(String, Option<String>)> {
            self.state.requests.lock().unwrap().clone()
        }
    }

    async fn handle_mock(mut stream: TcpStream, state: Arc<MockState>) {
        let Some(text) = read_request(&mut stream).await else {
            return;
        };
        let mut lines = text.lines();
        let path = lines
            .next()
            .and_then(|line| line.split_whitespace().nth(1))
            .unwrap_or("/")
            .to_string();
        let range = lines.find_map(|line| {
            let (name, value) = line.split_once(':')?;
            if !name.eq_ignore_ascii_case("range") {
                return None;
            }
            value
                .trim()
                .strip_prefix("bytes=")?
                .strip_suffix('-')?
                .parse::<usize>()
                .ok()
        });
        state
            .requests
            .lock()
            .unwrap()
            .push((path.clone(), range.map(|start| format!("bytes={start}-"))));
        let active = state.active.fetch_add(1, Ordering::SeqCst) + 1;
        state.max_active.fetch_max(active, Ordering::SeqCst);

        let forced_failure = state
            .failures_left
            .try_update(Ordering::SeqCst, Ordering::SeqCst, |left| {
                left.checked_sub(1)
            })
            .is_ok();
        let body = if forced_failure {
            None
        } else {
            state.routes.get(&path).cloned()
        };
        match body {
            None => {
                if forced_failure {
                    send_response(
                        &mut stream,
                        "503 Service Unavailable",
                        &[],
                        b"",
                        &state.config,
                    )
                    .await;
                } else {
                    send_response(&mut stream, "404 Not Found", &[], b"missing", &state.config)
                        .await;
                }
            }
            Some(body) => {
                if !state.config.hold.is_zero() {
                    tokio::time::sleep(state.config.hold).await;
                }
                match range {
                    Some(start) if start < body.len() => {
                        let total = body.len();
                        let headers = vec![(
                            "Content-Range",
                            format!("bytes {start}-{}/{}", total - 1, total),
                        )];
                        send_response(
                            &mut stream,
                            "206 Partial Content",
                            &headers,
                            &body[start..],
                            &state.config,
                        )
                        .await;
                    }
                    Some(_) => {
                        let headers = vec![("Content-Range", format!("bytes */{}", body.len()))];
                        send_response(
                            &mut stream,
                            "416 Range Not Satisfiable",
                            &headers,
                            b"",
                            &state.config,
                        )
                        .await;
                    }
                    None => {
                        send_response(&mut stream, "200 OK", &[], &body, &state.config).await;
                    }
                }
            }
        }
        state.active.fetch_sub(1, Ordering::SeqCst);
    }

    async fn read_request(stream: &mut TcpStream) -> Option<String> {
        let mut bytes = Vec::new();
        let mut chunk = [0u8; 1024];
        loop {
            let read = stream.read(&mut chunk).await.ok()?;
            if read == 0 {
                return None;
            }
            bytes.extend_from_slice(&chunk[..read]);
            if bytes.windows(4).any(|window| window == b"\r\n\r\n") || bytes.len() > 16 * 1024 {
                break;
            }
        }
        Some(String::from_utf8_lossy(&bytes).into_owned())
    }

    async fn send_response(
        stream: &mut TcpStream,
        status: &str,
        extra_headers: &[(&str, String)],
        body: &[u8],
        config: &MockConfig,
    ) {
        let mut head = format!(
            "HTTP/1.1 {status}\r\nConnection: close\r\nAccept-Ranges: bytes\r\nContent-Length: {}\r\n",
            body.len()
        );
        for (name, value) in extra_headers {
            head.push_str(name);
            head.push_str(": ");
            head.push_str(value);
            head.push_str("\r\n");
        }
        head.push_str("\r\n");
        if stream.write_all(head.as_bytes()).await.is_err() {
            return;
        }
        if config.chunk_size == 0 {
            let _ = stream.write_all(body).await;
        } else {
            for part in body.chunks(config.chunk_size) {
                if stream.write_all(part).await.is_err() {
                    return;
                }
                let _ = stream.flush().await;
                tokio::time::sleep(config.chunk_delay).await;
            }
        }
        let _ = stream.shutdown().await;
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn runs_at_most_max_workers_items_and_finishes_all() {
        let server = MockServer::start(
            &[
                ("/a", b"alpha"),
                ("/b", b"bravo"),
                ("/c", b"charlie"),
                ("/d", b"delta"),
            ],
            MockConfig {
                hold: Duration::from_millis(200),
                ..MockConfig::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let snapshots = Arc::new(Mutex::new(Vec::new()));
        let sink = Arc::clone(&snapshots);
        let queue = DownloadQueue::new(
            DownloadQueueConfig { max_workers: 2 },
            test_downloader(2),
            move |snapshot| sink.lock().unwrap().push(snapshot.clone()),
        );
        let files = [
            ("/a", "a.bin", b"alpha".as_slice()),
            ("/b", "b.bin", b"bravo".as_slice()),
            ("/c", "c.bin", b"charlie".as_slice()),
            ("/d", "d.bin", b"delta".as_slice()),
        ];
        let mut ids = Vec::new();
        for (path, name, body) in files {
            ids.push(
                queue
                    .add(request(&server, path, &root, name, body))
                    .unwrap(),
            );
        }
        for id in &ids {
            let snapshot = tokio::time::timeout(
                test_timeout(),
                queue.wait_for_status(*id, &[QueueStatus::Done]),
            )
            .await
            .unwrap()
            .unwrap();
            assert_eq!(snapshot.status, QueueStatus::Done);
            assert_eq!(snapshot.attempts, 1);
            assert!(snapshot.error.is_none());
            assert_eq!(snapshot.downloaded_bytes, snapshot.total_bytes.unwrap());
        }
        for (_, name, body) in files {
            assert_eq!(std::fs::read(root.join(name)).unwrap(), body);
        }
        assert_eq!(server.state.max_active.load(Ordering::SeqCst), 2);
        let snapshots = snapshots.lock().unwrap();
        assert!(snapshots.iter().any(|snapshot| snapshot
            .items
            .iter()
            .any(|item| item.status == QueueStatus::Running)));
        assert!(snapshots.iter().any(|snapshot| snapshot
            .items
            .iter()
            .any(|item| item.status == QueueStatus::Done && item.downloaded_bytes == 5)));
        assert!(snapshots
            .iter()
            .any(|snapshot| snapshot.items.iter().any(|item| item
                .destination
                .as_ref()
                .is_some_and(|path| path.ends_with("a.bin")))));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn single_worker_downloads_in_queue_order() {
        let server = MockServer::start(
            &[("/a", b"a"), ("/b", b"b"), ("/c", b"c")],
            MockConfig::default(),
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 0);
        let mut ids = Vec::new();
        for (path, name, body) in [
            ("/a", "a.bin", b"a".as_slice()),
            ("/b", "b.bin", b"b".as_slice()),
            ("/c", "c.bin", b"c".as_slice()),
        ] {
            ids.push(
                queue
                    .add(request(&server, path, &root, name, body))
                    .unwrap(),
            );
        }
        for id in ids {
            tokio::time::timeout(
                test_timeout(),
                queue.wait_for_status(id, &[QueueStatus::Done]),
            )
            .await
            .unwrap()
            .unwrap();
        }
        let paths: Vec<String> = server
            .requests()
            .into_iter()
            .map(|(path, _)| path)
            .collect();
        assert_eq!(paths, vec!["/a", "/b", "/c"]);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn pause_keeps_part_and_resume_continues_with_range() {
        let body: Vec<u8> = (0..64 * 1024).map(|index| (index % 251) as u8).collect();
        let server = MockServer::start(
            &[("/big.bin", body.as_slice())],
            MockConfig {
                chunk_size: 4096,
                chunk_delay: Duration::from_millis(25),
                ..MockConfig::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 2);
        let id = queue
            .add(request(&server, "/big.bin", &root, "big.bin", &body))
            .unwrap();

        tokio::time::timeout(
            test_timeout(),
            queue.wait_for(id, |snapshot| snapshot.downloaded_bytes > 0),
        )
        .await
        .unwrap()
        .unwrap();
        let paused = queue.pause(id).await.unwrap();
        assert_eq!(paused.status, QueueStatus::Paused);
        assert!(paused.downloaded_bytes > 0);
        assert!(paused.downloaded_bytes < body.len() as u64);
        let part = root.join("big.bin.part");
        let part_bytes = std::fs::metadata(&part).unwrap().len();
        assert!(part_bytes > 0 && part_bytes < body.len() as u64);
        assert!(!root.join("big.bin").exists());

        let resumed = queue.resume(id).await.unwrap();
        assert_eq!(resumed.status, QueueStatus::Queued);
        let done = tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(id, &[QueueStatus::Done]),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.status, QueueStatus::Done);
        assert_eq!(std::fs::read(root.join("big.bin")).unwrap(), body);
        assert!(!part.exists());

        let requests = server.requests();
        assert_eq!(requests.len(), 2);
        assert_eq!(requests[0].1, None);
        assert_eq!(
            requests[1].1,
            Some(format!("bytes={part_bytes}-")),
            "resume must ask for the retained part's offset"
        );
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn cancel_works_for_queued_and_running_items() {
        let body: Vec<u8> = (0..32 * 1024).map(|index| (index % 239) as u8).collect();
        let server = MockServer::start(
            &[("/one.bin", body.as_slice()), ("/two.bin", body.as_slice())],
            MockConfig {
                chunk_size: 4096,
                chunk_delay: Duration::from_millis(25),
                ..MockConfig::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 2);
        let first = queue
            .add(request(&server, "/one.bin", &root, "one.bin", &body))
            .unwrap();
        tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(first, &[QueueStatus::Running]),
        )
        .await
        .unwrap()
        .unwrap();
        let second = queue
            .add(request(&server, "/two.bin", &root, "two.bin", &body))
            .unwrap();
        assert_eq!(queue.item(second).unwrap().status, QueueStatus::Queued);

        let cancelled_second = queue.cancel(second).await.unwrap();
        assert_eq!(cancelled_second.status, QueueStatus::Cancelled);
        let cancelled_first = queue.cancel(first).await.unwrap();
        assert_eq!(cancelled_first.status, QueueStatus::Cancelled);
        assert!(!root.join("one.bin").exists());
        assert!(!root.join("two.bin").exists());
        assert!(!root.join("two.bin.part").exists());
        assert!(matches!(
            queue.pause(first).await,
            Err(QueueError::InvalidTransition {
                status: QueueStatus::Cancelled,
                ..
            })
        ));
        assert!(matches!(
            queue.cancel(second).await,
            Err(QueueError::InvalidTransition {
                status: QueueStatus::Cancelled,
                ..
            })
        ));

        // A cancelled item keeps its .part and can be resumed later.
        let resumed = queue.resume(first).await.unwrap();
        assert_eq!(resumed.status, QueueStatus::Queued);
        let done = tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(first, &[QueueStatus::Done]),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.status, QueueStatus::Done);
        assert_eq!(std::fs::read(root.join("one.bin")).unwrap(), body);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn failure_is_propagated_and_retry_requeues_the_item() {
        let body = b"recovered after retry".to_vec();
        let server = MockServer::start(
            &[("/flaky.bin", body.as_slice())],
            MockConfig {
                fail_first: 1,
                ..MockConfig::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 0);
        let id = queue
            .add(request(&server, "/flaky.bin", &root, "flaky.bin", &body))
            .unwrap();
        let failed = tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(id, &[QueueStatus::Failed]),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(failed.status, QueueStatus::Failed);
        assert!(
            failed.error.as_deref().unwrap().contains("503"),
            "{failed:?}"
        );
        assert_eq!(failed.attempts, 1);
        assert_eq!(failed.total_bytes, Some(body.len() as u64));
        assert_eq!(failed.downloaded_bytes, 0);
        assert!(queue
            .wait_for(id, |snapshot| snapshot.error.is_some())
            .await
            .unwrap()
            .error
            .is_some());

        assert!(matches!(
            queue.retry(id).await.unwrap().status,
            QueueStatus::Queued
        ));
        let done = tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(id, &[QueueStatus::Done]),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.status, QueueStatus::Done);
        assert!(done.error.is_none());
        assert_eq!(done.attempts, 1);
        assert_eq!(std::fs::read(root.join("flaky.bin")).unwrap(), body);
        assert!(matches!(
            queue.retry(id).await,
            Err(QueueError::InvalidTransition {
                status: QueueStatus::Done,
                ..
            })
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn downloader_retries_are_reported_in_the_snapshot() {
        let body = b"served on the second attempt".to_vec();
        let server = MockServer::start(
            &[("/retry.bin", body.as_slice())],
            MockConfig {
                fail_first: 1,
                ..MockConfig::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 1);
        let id = queue
            .add(request(&server, "/retry.bin", &root, "retry.bin", &body))
            .unwrap();
        let done = tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(id, &[QueueStatus::Done]),
        )
        .await
        .unwrap()
        .unwrap();
        assert_eq!(done.status, QueueStatus::Done);
        assert_eq!(done.attempts, 2);
        assert_eq!(std::fs::read(root.join("retry.bin")).unwrap(), body);
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn unknown_id_and_invalid_transitions_are_reported() {
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 0);
        assert!(queue.item(99).is_none());
        assert!(matches!(
            queue.pause(99).await,
            Err(QueueError::NotFound(99))
        ));
        assert!(matches!(
            queue.cancel(99).await,
            Err(QueueError::NotFound(99))
        ));
        assert!(matches!(
            queue.resume(99).await,
            Err(QueueError::NotFound(99))
        ));
        let request = DownloadRequest::new(
            "http://127.0.0.1:1/none",
            &root,
            file("never.bin", b"never"),
        );
        let id = queue.add(request).unwrap();
        // The worker fails this request; a queued/running item cannot be resumed/retried.
        let _ = tokio::time::timeout(
            test_timeout(),
            queue.wait_for_status(id, &[QueueStatus::Failed]),
        )
        .await
        .unwrap()
        .unwrap();
        assert!(matches!(
            queue.retry(id).await.unwrap().status,
            QueueStatus::Queued
        ));
        assert!(matches!(
            queue.pause(id).await.unwrap().status,
            QueueStatus::Queued | QueueStatus::Paused
        ));
    }

    #[tokio::test(flavor = "multi_thread", worker_threads = 2)]
    async fn shutdown_pauses_running_items_and_joins_workers() {
        let body: Vec<u8> = (0..64 * 1024).map(|index| (index % 241) as u8).collect();
        let server = MockServer::start(
            &[
                ("/slow.bin", body.as_slice()),
                ("/next.bin", body.as_slice()),
            ],
            MockConfig {
                chunk_size: 4096,
                chunk_delay: Duration::from_millis(25),
                ..MockConfig::default()
            },
        )
        .await;
        let directory = tempfile::tempdir().unwrap();
        let root = std::fs::canonicalize(directory.path()).unwrap();
        let queue = queue(1, 2);
        let first = queue
            .add(request(&server, "/slow.bin", &root, "slow.bin", &body))
            .unwrap();
        tokio::time::timeout(
            test_timeout(),
            queue.wait_for(first, |snapshot| snapshot.downloaded_bytes > 0),
        )
        .await
        .unwrap()
        .unwrap();
        let second = queue
            .add(request(&server, "/next.bin", &root, "next.bin", &body))
            .unwrap();
        assert_eq!(queue.item(second).unwrap().status, QueueStatus::Queued);

        let snapshot = tokio::time::timeout(test_timeout(), queue.shutdown())
            .await
            .unwrap();
        assert_eq!(snapshot.items[0].status, QueueStatus::Paused);
        assert_eq!(snapshot.items[1].status, QueueStatus::Queued);
        assert_eq!(snapshot.active, 2);
        assert!(snapshot.items[0].downloaded_bytes > 0);
        let paused_bytes = snapshot.items[0].downloaded_bytes;

        // Workers are joined: no further progress arrives after shutdown returns.
        tokio::time::sleep(Duration::from_millis(100)).await;
        assert_eq!(queue.item(first).unwrap().downloaded_bytes, paused_bytes);
        assert!(root.join("slow.bin.part").exists());
        assert!(!root.join("slow.bin").exists());

        let request =
            DownloadRequest::new(server.url("/late.bin"), &root, file("late.bin", b"late"));
        assert!(matches!(queue.add(request), Err(QueueError::Shutdown)));
        assert!(matches!(
            queue.resume(second).await,
            Err(QueueError::Shutdown)
        ));
        assert!(matches!(
            queue.retry(first).await,
            Err(QueueError::Shutdown)
        ));

        // A second shutdown is harmless and reports the same stopped state.
        let again = tokio::time::timeout(test_timeout(), queue.shutdown())
            .await
            .unwrap();
        assert_eq!(again.items[0].status, QueueStatus::Paused);
        assert_eq!(again.items[1].status, QueueStatus::Queued);
    }
}
