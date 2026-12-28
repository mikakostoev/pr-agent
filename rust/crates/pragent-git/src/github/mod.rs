//! The GitHub provider: URL shapes, wire models, the REST/GraphQL client, and the provider.

pub mod client;
pub mod models;
pub mod provider;
pub mod url;

pub use client::GitHubApi;
pub use provider::{GitHubConfig, GitHubProvider};
