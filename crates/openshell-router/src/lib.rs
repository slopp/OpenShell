// SPDX-FileCopyrightText: Copyright (c) 2025-2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
// SPDX-License-Identifier: Apache-2.0

mod backend;
pub mod config;
mod mock;

pub use backend::{
    ProxyResponse, StreamingProxyResponse, ValidatedEndpoint, ValidationFailure,
    ValidationFailureKind, verify_backend_endpoint,
};
use config::{ResolvedRoute, RouterConfig};
use tracing::info;

#[derive(Debug, thiserror::Error)]
pub enum RouterError {
    #[error("route not found for route '{0}'")]
    RouteNotFound(String),
    #[error("no compatible route for protocol '{0}'")]
    NoCompatibleRoute(String),
    #[error("unauthorized: {0}")]
    Unauthorized(String),
    #[error("upstream unavailable: {0}")]
    UpstreamUnavailable(String),
    #[error("upstream protocol error: {0}")]
    UpstreamProtocol(String),
    #[error("internal error: {0}")]
    Internal(String),
}

#[derive(Debug)]
pub struct Router {
    routes: Vec<ResolvedRoute>,
    client: reqwest::Client,
}

impl Router {
    pub fn new() -> Result<Self, RouterError> {
        let client = reqwest::Client::builder()
            .build()
            .map_err(|e| RouterError::Internal(format!("failed to build HTTP client: {e}")))?;
        Ok(Self {
            routes: Vec::new(),
            client,
        })
    }

    pub fn from_config(config: &RouterConfig) -> Result<Self, RouterError> {
        let resolved = config.resolve_routes()?;
        let mut router = Self::new()?;
        router.routes = resolved;
        Ok(router)
    }

    /// Proxy a raw HTTP request to the first compatible route from `candidates`.
    ///
    /// When `model_hint` is provided, prefers a route whose configured `model`
    /// matches the hint (for multi-model routing). Falls back to protocol-based
    /// selection when no model match is found, preserving backward compatibility.
    pub async fn proxy_with_candidates(
        &self,
        source_protocol: &str,
        method: &str,
        path: &str,
        headers: Vec<(String, String)>,
        body: bytes::Bytes,
        candidates: &[ResolvedRoute],
        model_hint: Option<&str>,
    ) -> Result<ProxyResponse, RouterError> {
        let normalized_source = source_protocol.trim().to_ascii_lowercase();
        let route = select_route(candidates, &normalized_source, model_hint)
            .ok_or_else(|| RouterError::NoCompatibleRoute(source_protocol.to_string()))?;

        info!(
            protocols = %route.protocols.join(","),
            endpoint = %route.endpoint,
            model = %route.model,
            method = %method,
            path = %path,
            "routing proxy inference request"
        );

        if mock::is_mock_route(route) {
            info!(endpoint = %route.endpoint, "returning mock response");
            return Ok(mock::mock_response(route, &normalized_source));
        }

        backend::proxy_to_backend(
            &self.client,
            route,
            &normalized_source,
            method,
            path,
            headers,
            body,
        )
        .await
    }

    /// Streaming variant of [`proxy_with_candidates`](Self::proxy_with_candidates).
    ///
    /// Returns response headers immediately without buffering the body.
    /// The caller streams body chunks via [`StreamingProxyResponse::response`].
    pub async fn proxy_with_candidates_streaming(
        &self,
        source_protocol: &str,
        method: &str,
        path: &str,
        headers: Vec<(String, String)>,
        body: bytes::Bytes,
        candidates: &[ResolvedRoute],
        model_hint: Option<&str>,
    ) -> Result<StreamingProxyResponse, RouterError> {
        let normalized_source = source_protocol.trim().to_ascii_lowercase();
        let route = select_route(candidates, &normalized_source, model_hint)
            .ok_or_else(|| RouterError::NoCompatibleRoute(source_protocol.to_string()))?;

        info!(
            protocols = %route.protocols.join(","),
            endpoint = %route.endpoint,
            model = %route.model,
            method = %method,
            path = %path,
            "routing proxy inference request (streaming)"
        );

        if mock::is_mock_route(route) {
            info!(endpoint = %route.endpoint, "returning mock response (buffered)");
            let buffered = mock::mock_response(route, &normalized_source);
            return Ok(StreamingProxyResponse::from_buffered(buffered));
        }

        backend::proxy_to_backend_streaming(
            &self.client,
            route,
            &normalized_source,
            method,
            path,
            headers,
            body,
        )
        .await
    }
}

/// Select the best route from `candidates` for a given protocol and optional model hint.
///
/// When `model_hint` is provided, tries to find a route whose `model` field
/// matches and whose protocols include the requested protocol. If no model
/// match is found (or no hint is given), falls back to the first
/// protocol-compatible route. This two-phase selection enables multi-model
/// routing while preserving backward compatibility with single-route configs.
fn select_route<'a>(
    candidates: &'a [ResolvedRoute],
    normalized_protocol: &str,
    model_hint: Option<&str>,
) -> Option<&'a ResolvedRoute> {
    // Phase 1: model-hint match (protocol + model must both match).
    if let Some(hint) = model_hint {
        if let Some(route) = candidates.iter().find(|r| {
            r.model == hint && r.protocols.iter().any(|p| p == normalized_protocol)
        }) {
            return Some(route);
        }
    }

    // Phase 2: fall back to first protocol-compatible route.
    candidates
        .iter()
        .find(|r| r.protocols.iter().any(|p| p == normalized_protocol))
}

#[cfg(test)]
mod tests {
    use super::*;
    use config::{RouteConfig, RouterConfig};

    fn test_config() -> RouterConfig {
        RouterConfig {
            routes: vec![RouteConfig {
                name: "inference.local".to_string(),
                endpoint: "http://localhost:8000/v1".to_string(),
                model: "meta/llama-3.1-8b-instruct".to_string(),
                provider_type: None,
                protocols: vec!["openai_chat_completions".to_string()],
                api_key: Some("test-key".to_string()),
                api_key_env: None,
            }],
        }
    }

    #[test]
    fn router_resolves_routes_from_config() {
        let router = Router::from_config(&test_config()).unwrap();
        assert_eq!(router.routes.len(), 1);
        assert_eq!(router.routes[0].protocols, vec!["openai_chat_completions"]);
    }

    #[test]
    fn config_missing_api_key_returns_error() {
        let config = RouterConfig {
            routes: vec![RouteConfig {
                name: "inference.local".to_string(),
                endpoint: "http://localhost".to_string(),
                model: "test-model".to_string(),
                provider_type: None,
                protocols: vec!["openai_chat_completions".to_string()],
                api_key: None,
                api_key_env: None,
            }],
        };
        let err = Router::from_config(&config).unwrap_err();
        assert!(matches!(err, RouterError::Internal(_)));
    }

    fn make_route(model: &str, protocols: &[&str]) -> ResolvedRoute {
        ResolvedRoute {
            name: "inference.local".to_string(),
            endpoint: "http://localhost:8000/v1".to_string(),
            model: model.to_string(),
            api_key: "test-key".to_string(),
            protocols: protocols.iter().map(|p| (*p).to_string()).collect(),
            auth: config::AuthHeader::Bearer,
            default_headers: Vec::new(),
            timeout: config::DEFAULT_ROUTE_TIMEOUT,
        }
    }

    #[test]
    fn select_route_with_model_hint_picks_matching_model() {
        let candidates = vec![
            make_route("text/llama-70b", &["openai_chat_completions"]),
            make_route("vision/omni-30b", &["openai_chat_completions"]),
        ];

        let route = select_route(&candidates, "openai_chat_completions", Some("vision/omni-30b"));
        assert!(route.is_some());
        assert_eq!(route.unwrap().model, "vision/omni-30b");
    }

    #[test]
    fn select_route_without_model_hint_picks_first_protocol_match() {
        let candidates = vec![
            make_route("text/llama-70b", &["openai_chat_completions"]),
            make_route("vision/omni-30b", &["openai_chat_completions"]),
        ];

        let route = select_route(&candidates, "openai_chat_completions", None);
        assert!(route.is_some());
        assert_eq!(route.unwrap().model, "text/llama-70b");
    }

    #[test]
    fn select_route_model_hint_not_found_falls_back_to_protocol() {
        let candidates = vec![
            make_route("text/llama-70b", &["openai_chat_completions"]),
        ];

        let route = select_route(
            &candidates,
            "openai_chat_completions",
            Some("nonexistent/model"),
        );
        assert!(route.is_some());
        assert_eq!(route.unwrap().model, "text/llama-70b");
    }

    #[test]
    fn select_route_model_hint_requires_protocol_match() {
        let candidates = vec![
            make_route("text/llama-70b", &["anthropic_messages"]),
            make_route("vision/omni-30b", &["openai_chat_completions"]),
        ];

        // Model hint matches first route, but protocol doesn't — should pick second
        let route = select_route(
            &candidates,
            "openai_chat_completions",
            Some("text/llama-70b"),
        );
        assert!(route.is_some());
        assert_eq!(route.unwrap().model, "vision/omni-30b");
    }

    #[test]
    fn select_route_empty_candidates_returns_none() {
        let route = select_route(&[], "openai_chat_completions", Some("any-model"));
        assert!(route.is_none());
    }

    #[test]
    fn select_route_no_protocol_match_returns_none() {
        let candidates = vec![
            make_route("text/llama-70b", &["anthropic_messages"]),
        ];

        let route = select_route(&candidates, "openai_chat_completions", None);
        assert!(route.is_none());
    }
}
