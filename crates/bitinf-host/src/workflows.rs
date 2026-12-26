//! Small deterministic host workflow: checking whether an app update exists.
//!
//! The state machine models the observable states the desktop host moves
//! through around an update check. It performs no I/O; callers deliver the
//! check result as an event and render the resulting state.

use crate::host_api::UpdateInfo;
use serde::{Deserialize, Serialize};

#[derive(Debug, Clone, PartialEq, Eq, Serialize, Deserialize)]
#[serde(tag = "state", rename_all = "snake_case")]
pub enum UpdateWorkflow {
    Idle,
    Checking { current: String },
    UpToDate { current: String, latest: String },
    UpdateAvailable(UpdateInfo),
    Failed { message: String },
}

#[derive(Debug, Clone, PartialEq, Eq)]
pub enum UpdateEvent {
    CheckRequested { current: String },
    CheckSucceeded(UpdateInfo),
    CheckFailed { message: String },
    Dismiss,
}

#[derive(Debug, thiserror::Error, PartialEq, Eq)]
pub enum WorkflowError {
    #[error("an update check is already running")]
    AlreadyChecking,
    #[error("no update check is in progress")]
    NotChecking,
    #[error("current version must not be empty")]
    EmptyVersion,
    #[error("update check failed: {0}")]
    Failed(String),
}

impl UpdateWorkflow {
    pub fn new() -> Self {
        Self::Idle
    }

    /// Apply one event and return the new state.
    pub fn apply(&mut self, event: UpdateEvent) -> Result<&Self, WorkflowError> {
        match event {
            UpdateEvent::CheckRequested { current } => {
                if current.trim().is_empty() {
                    return Err(WorkflowError::EmptyVersion);
                }
                if matches!(self, Self::Checking { .. }) {
                    return Err(WorkflowError::AlreadyChecking);
                }
                *self = Self::Checking { current };
            }
            UpdateEvent::CheckSucceeded(info) => {
                let Self::Checking { current } = self else {
                    return Err(WorkflowError::NotChecking);
                };
                if info.available() {
                    *self = Self::UpdateAvailable(info);
                } else {
                    *self = Self::UpToDate {
                        current: current.clone(),
                        latest: info.latest,
                    };
                }
            }
            UpdateEvent::CheckFailed { message } => {
                if !matches!(self, Self::Checking { .. }) {
                    return Err(WorkflowError::NotChecking);
                }
                *self = Self::Failed {
                    message: message.clone(),
                };
                return Err(WorkflowError::Failed(message));
            }
            UpdateEvent::Dismiss => {
                if matches!(
                    self,
                    Self::UpdateAvailable(_) | Self::UpToDate { .. } | Self::Failed { .. }
                ) {
                    *self = Self::Idle;
                }
            }
        }
        Ok(self)
    }

    pub fn is_busy(&self) -> bool {
        matches!(self, Self::Checking { .. })
    }

    pub fn message(&self) -> String {
        match self {
            Self::Idle => "Updates are checked when you ask.".into(),
            Self::Checking { current } => format!("Checking for updates (running {current})..."),
            Self::UpToDate { current, .. } => {
                format!("{} {current} is up to date.", crate::compat::NAME)
            }
            Self::UpdateAvailable(info) => format!(
                "{} {} is available (running {}).",
                crate::compat::NAME,
                info.latest,
                info.current
            ),
            Self::Failed { message } => format!("Update check failed: {message}"),
        }
    }
}

impl Default for UpdateWorkflow {
    fn default() -> Self {
        Self::new()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn info(latest: &str) -> UpdateInfo {
        UpdateInfo {
            current: "0.2.33".into(),
            latest: latest.into(),
            changelog_url: None,
        }
    }

    #[test]
    fn successful_check_moves_to_up_to_date_or_available() {
        let mut wf = UpdateWorkflow::new();
        wf.apply(UpdateEvent::CheckRequested {
            current: "0.2.33".into(),
        })
        .unwrap();
        assert!(wf.is_busy());
        wf.apply(UpdateEvent::CheckSucceeded(info("0.2.33")))
            .unwrap();
        assert_eq!(
            wf,
            UpdateWorkflow::UpToDate {
                current: "0.2.33".into(),
                latest: "0.2.33".into()
            }
        );
        wf.apply(UpdateEvent::CheckRequested {
            current: "0.2.33".into(),
        })
        .unwrap();
        wf.apply(UpdateEvent::CheckSucceeded(info("0.2.34")))
            .unwrap();
        assert!(matches!(wf, UpdateWorkflow::UpdateAvailable(_)));
        wf.apply(UpdateEvent::Dismiss).unwrap();
        assert_eq!(wf, UpdateWorkflow::Idle);
    }

    #[test]
    fn failed_check_reports_error_and_leaves_checking_state() {
        let mut wf = UpdateWorkflow::new();
        wf.apply(UpdateEvent::CheckRequested {
            current: "0.2.33".into(),
        })
        .unwrap();
        let err = wf
            .apply(UpdateEvent::CheckFailed {
                message: "offline".into(),
            })
            .unwrap_err();
        assert_eq!(err, WorkflowError::Failed("offline".into()));
        assert_eq!(
            wf,
            UpdateWorkflow::Failed {
                message: "offline".into()
            }
        );
    }

    #[test]
    fn invalid_transitions_leave_state_unchanged() {
        let mut wf = UpdateWorkflow::new();
        assert_eq!(
            wf.apply(UpdateEvent::CheckSucceeded(info("0.2.34"))),
            Err(WorkflowError::NotChecking)
        );
        assert_eq!(
            wf.apply(UpdateEvent::CheckRequested {
                current: " ".into()
            }),
            Err(WorkflowError::EmptyVersion)
        );
        assert_eq!(wf, UpdateWorkflow::Idle);
        wf.apply(UpdateEvent::CheckRequested {
            current: "0.2.33".into(),
        })
        .unwrap();
        assert_eq!(
            wf.apply(UpdateEvent::CheckRequested {
                current: "0.2.33".into()
            }),
            Err(WorkflowError::AlreadyChecking)
        );
    }
}
