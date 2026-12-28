//! Opt-in OTLP export of the metrics snapshot, matching `pr_agent/telemetry/config.py`.
//!
//! Behind the `otlp` feature, which is **off by default**. Two deliberate differences from the
//! Python module, both reported in the PR that introduced this crate:
//!
//! - No HTTP client lives here. [`OtlpTransport`] is the seam: wave 2 passes a `reqwest`-backed
//!   implementation, and this crate stays free of a second HTTP stack and of a build that needs
//!   one.
//! - No Prometheus exporter and no scrape server. The Python `prometheus` exporter needs
//!   multiprocess state files and a client library; that is wave 2 work, not a stub here.
//!
//! The settings validation is ported as-is, including the parts that exist to fail closed:
//! `OTEL.EXPORTER_TYPE=otlp` without `OTEL.OTLP_ENDPOINT` disables telemetry instead of falling
//! back to another exporter, and an unknown exporter type or protocol is an error rather than a
//! silent default. Endpoint and headers are secrets and never appear in a message.

use std::collections::BTreeMap;

use pragent_core::ports::SettingsView;
use pragent_core::{PragentError, Result};
use serde_json::{Value, json};

use crate::metrics::{CounterName, Labels, MetricsSnapshot};

/// The exporter types `OTEL.EXPORTER_TYPE` accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum ExporterType {
    /// Export to an OTLP collector.
    Otlp,
    /// Print to the process console.
    Console,
    /// Expose a Prometheus scrape endpoint. Recognised so a misconfiguration fails clearly; the
    /// exporter itself is not part of this wave.
    Prometheus,
    /// Export nothing.
    None,
}

impl ExporterType {
    /// The canonical spelling used in `OTEL.EXPORTER_TYPE`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            ExporterType::Otlp => "otlp",
            ExporterType::Console => "console",
            ExporterType::Prometheus => "prometheus",
            ExporterType::None => "none",
        }
    }

    /// Parse the setting, case- and whitespace-insensitively.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "otlp" => Some(ExporterType::Otlp),
            "console" => Some(ExporterType::Console),
            "prometheus" => Some(ExporterType::Prometheus),
            "none" => Some(ExporterType::None),
            _ => None,
        }
    }

    /// Every accepted value, sorted, for an error message.
    #[must_use]
    pub fn accepted() -> [&'static str; 4] {
        ["console", "none", "otlp", "prometheus"]
    }
}

/// The transports `OTEL.OTLP_PROTOCOL` accepts.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum OtlpProtocol {
    /// OTLP over HTTP with a JSON or protobuf body.
    #[default]
    Http,
    /// OTLP over gRPC.
    Grpc,
}

impl OtlpProtocol {
    /// The canonical spelling used in `OTEL.OTLP_PROTOCOL`.
    #[must_use]
    pub fn as_str(self) -> &'static str {
        match self {
            OtlpProtocol::Http => "http",
            OtlpProtocol::Grpc => "grpc",
        }
    }

    /// Parse the setting, case- and whitespace-insensitively.
    #[must_use]
    pub fn parse(value: &str) -> Option<Self> {
        match value.trim().to_lowercase().as_str() {
            "http" => Some(OtlpProtocol::Http),
            "grpc" => Some(OtlpProtocol::Grpc),
            _ => None,
        }
    }
}

/// A validated telemetry configuration.
///
/// `is_enabled == false` means "no telemetry", which is the state for every failure mode in
/// Python that is not a configuration *error*.
#[derive(Debug, Clone, PartialEq, Eq, Default)]
pub struct TelemetryConfig {
    /// Whether telemetry was opted into *and* is fully configured.
    pub is_enabled: bool,
    /// The selected exporter.
    pub exporter_type: Option<ExporterType>,
    /// `service.name` on the exported resource.
    pub service_name: Option<String>,
    /// `service.version` on the exported resource.
    pub service_version: Option<String>,
    /// `deployment.environment` on the exported resource.
    pub environment: Option<String>,
    /// Where the collector listens. A secret: never logged.
    pub otlp_endpoint: Option<String>,
    /// Extra headers for the collector request. A secret: never logged.
    pub otlp_headers: BTreeMap<String, String>,
    /// Per-export deadline in seconds.
    pub otlp_timeout_secs: u64,
    /// The OTLP transport.
    pub otlp_protocol: OtlpProtocol,
}

/// Read and validate the `OTEL.*` settings, mirroring `get_otel_config`.
///
/// # Errors
///
/// Returns [`PragentError::Config`] for an unknown `OTEL.EXPORTER_TYPE` or `OTEL.OTLP_PROTOCOL`:
/// both are closed sets, and a typo must fail instead of disabling telemetry quietly.
pub fn telemetry_config(settings: &dyn SettingsView) -> Result<TelemetryConfig> {
    if !crate::metrics_bool(settings, "otel.is_enabled", false) {
        return Ok(TelemetryConfig::default());
    }

    let exporter_type = settings
        .get_str("otel.exporter_type")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    let exporter = match &exporter_type {
        Some(value) => Some(ExporterType::parse(value).ok_or_else(|| {
            PragentError::Config(format!(
                "Invalid OTEL.EXPORTER_TYPE '{value}'. Valid options are: {}",
                ExporterType::accepted().join(", ")
            ))
        })?),
        None => None,
    };

    let protocol_text = settings
        .get_str("otel.otlp_protocol")
        .map(|value| value.trim().to_lowercase())
        .filter(|value| !value.is_empty())
        .unwrap_or_else(|| OtlpProtocol::Http.as_str().to_string());
    let protocol = OtlpProtocol::parse(&protocol_text).ok_or_else(|| {
        PragentError::Config(format!(
            "Invalid OTEL.OTLP_PROTOCOL '{protocol_text}'. Valid options are: grpc, http"
        ))
    })?;

    let service_name = settings.get_str("otel.service_name").filter(|value| !value.is_empty());
    let environment = settings.get_str("otel.environment").filter(|value| !value.is_empty());
    let (Some(exporter), Some(service_name), Some(environment)) = (exporter, service_name, environment) else {
        // Python warns and falls back to non-OTEL mode rather than failing the command.
        return Ok(TelemetryConfig::default());
    };

    let otlp_endpoint = settings
        .get_str("otel.otlp_endpoint")
        .map(|value| value.trim().to_string())
        .filter(|value| !value.is_empty());
    // Fail closed: opted-in telemetry content was consented for the OTLP destination only, so a
    // missing endpoint disables telemetry instead of redirecting it to another exporter.
    if exporter == ExporterType::Otlp && otlp_endpoint.is_none() {
        return Ok(TelemetryConfig::default());
    }

    Ok(TelemetryConfig {
        is_enabled: true,
        exporter_type: Some(exporter),
        service_name: Some(service_name),
        service_version: settings
            .get_str("otel.service_version")
            .filter(|value| !value.is_empty()),
        environment: Some(environment),
        otlp_endpoint,
        otlp_headers: settings
            .get_str("otel.otlp_headers")
            .map(|value| parse_headers(&value))
            .unwrap_or_default(),
        otlp_timeout_secs: settings
            .get_i64("otel.otlp_timeout")
            .and_then(|value| u64::try_from(value).ok())
            .unwrap_or(3),
        otlp_protocol: protocol,
    })
}

/// Parse `key1=value1,key2=value2` into headers, matching `_parse_otlp_headers`.
#[must_use]
pub fn parse_headers(raw: &str) -> BTreeMap<String, String> {
    raw.split(',')
        .filter_map(|pair| {
            let (name, value) = pair.split_once('=')?;
            let name = name.trim();
            (!name.is_empty()).then(|| (name.to_string(), value.trim().to_string()))
        })
        .collect()
}

/// Append the `/v1/{signal}` path OTLP/HTTP requires, matching `otlp_signal_endpoint`.
#[must_use]
pub fn signal_endpoint(endpoint: &str, signal: &str) -> String {
    let trimmed = endpoint.trim_end_matches('/');
    let suffix = format!("/v1/{signal}");
    if trimmed.ends_with(&suffix) {
        trimmed.to_string()
    } else {
        format!("{trimmed}{suffix}")
    }
}

/// The transport an [`OtlpExporter`] hands a payload to.
///
/// Implemented by the caller (wave 2 supplies a `reqwest` one) so this crate owns no HTTP stack.
pub trait OtlpTransport {
    /// POST `body` to `url` with `headers`, and report whether the collector accepted it.
    ///
    /// # Errors
    ///
    /// Returns [`PragentError::Provider`] or [`PragentError::Io`] on a transport failure. The
    /// message must not contain an endpoint or a header value.
    fn send(&self, url: &str, headers: &BTreeMap<String, String>, body: &[u8]) -> Result<()>;
}

/// Exports a [`MetricsSnapshot`] to an OTLP/HTTP collector.
#[derive(Debug, Clone)]
pub struct OtlpExporter<T: OtlpTransport> {
    transport: T,
    url: String,
    headers: BTreeMap<String, String>,
}

impl<T: OtlpTransport> OtlpExporter<T> {
    /// Build an exporter from a validated configuration.
    ///
    /// # Errors
    ///
    /// Returns [`PragentError::Config`] when telemetry is disabled or when the configured
    /// exporter is not OTLP: this type only knows how to talk OTLP.
    pub fn from_config(config: &TelemetryConfig, transport: T) -> Result<Self> {
        if !config.is_enabled || config.exporter_type != Some(ExporterType::Otlp) {
            return Err(PragentError::Config(
                "OTLP export requires OTEL.EXPORTER_TYPE='otlp' and OTEL.IS_ENABLED=true".to_string(),
            ));
        }
        let endpoint = config
            .otlp_endpoint
            .as_deref()
            .ok_or_else(|| PragentError::Config("OTEL.OTLP_ENDPOINT is not configured".to_string()))?;
        Ok(Self {
            transport,
            url: signal_endpoint(endpoint, "metrics"),
            headers: config.otlp_headers.clone(),
        })
    }

    /// The collector URL, without headers.
    #[must_use]
    pub fn url(&self) -> &str {
        &self.url
    }

    /// Encode the snapshot and hand it to the transport.
    ///
    /// # Errors
    ///
    /// As [`OtlpTransport::send`], plus a JSON encoding failure.
    pub fn export(&self, snapshot: &MetricsSnapshot, resource: &Resource) -> Result<()> {
        let body = serde_json::to_vec(&metrics_payload(snapshot, resource))?;
        self.transport.send(&self.url, &self.headers, &body)
    }
}

/// The `resource` attributes exported alongside the metrics.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct Resource {
    /// `service.name`.
    pub service_name: String,
    /// `service.version`, when known.
    pub service_version: Option<String>,
    /// `deployment.environment`.
    pub environment: String,
}

impl Resource {
    /// Build from a validated configuration, matching the Python `Resource.create` call.
    #[must_use]
    pub fn from_config(config: &TelemetryConfig) -> Self {
        Self {
            service_name: config.service_name.clone().unwrap_or_default(),
            service_version: config.service_version.clone(),
            environment: config.environment.clone().unwrap_or_default(),
        }
    }

    fn attributes(&self) -> Vec<Value> {
        let mut attributes = vec![
            attribute("service.name", &self.service_name),
            attribute("deployment.environment", &self.environment),
        ];
        if let Some(version) = &self.service_version {
            attributes.push(attribute("service.version", version));
        }
        attributes
    }
}

fn attribute(key: &str, value: &str) -> Value {
    json!({"key": key, "value": {"stringValue": value}})
}

fn labels_payload(labels: &Labels) -> Value {
    Value::Array(
        labels
            .as_pairs()
            .iter()
            .map(|(name, value)| attribute(name, value))
            .collect(),
    )
}

/// Encode a snapshot as an OTLP/JSON `resourceMetrics` payload.
///
/// The shape follows the OTLP JSON mapping: cumulative, monotonic sums with `asInt` string data
/// points, which is what a collector's JSON receiver expects.
#[must_use]
pub fn metrics_payload(snapshot: &MetricsSnapshot, resource: &Resource) -> Value {
    let metrics: Vec<Value> = CounterName::all()
        .into_iter()
        .map(|name| {
            let data_points: Vec<Value> = snapshot
                .counter(name)
                .iter()
                .map(|(labels, value)| {
                    json!({
                        "asInt": value.to_string(),
                        "attributes": labels_payload(labels),
                    })
                })
                .collect();
            json!({
                "name": name.instrument(),
                "description": name.description(),
                "unit": name.unit(),
                "sum": {
                    "aggregationTemporality": 2,
                    "isMonotonic": true,
                    "dataPoints": data_points,
                },
            })
        })
        .collect();
    json!({
        "resourceMetrics": [{
            "resource": {"attributes": resource.attributes()},
            "scopeMetrics": [{
                "scope": {"name": "pr_agent", "version": env!("CARGO_PKG_VERSION")},
                "metrics": metrics,
            }],
        }],
    })
}

#[cfg(test)]
mod tests {
    use std::sync::Mutex;

    use super::*;
    use crate::metrics::{Metrics, TokenType};

    /// One recorded export: URL, headers and body.
    type Sent = (String, BTreeMap<String, String>, Vec<u8>);

    #[derive(Debug)]
    struct Recording {
        sent: Mutex<Vec<Sent>>,
    }

    impl OtlpTransport for std::sync::Arc<Recording> {
        fn send(&self, url: &str, headers: &BTreeMap<String, String>, body: &[u8]) -> Result<()> {
            self.sent
                .lock()
                .expect("the recording lock")
                .push((url.to_string(), headers.clone(), body.to_vec()));
            Ok(())
        }
    }

    fn recording() -> std::sync::Arc<Recording> {
        std::sync::Arc::new(Recording {
            sent: Mutex::new(Vec::new()),
        })
    }

    struct Settings(Value);

    impl SettingsView for Settings {
        fn raw(&self, dotted_path: &str) -> Option<&Value> {
            let mut current = &self.0;
            for segment in dotted_path.split('.') {
                let map = current.as_object()?;
                current = map
                    .iter()
                    .find(|(key, _)| key.eq_ignore_ascii_case(segment))
                    .map(|(_, value)| value)?;
            }
            Some(current)
        }
    }

    fn enabled_settings() -> Settings {
        Settings(json!({
            "otel": {
                "is_enabled": true,
                "exporter_type": "otlp",
                "service_name": "pr-agent",
                "environment": "test",
                "otlp_endpoint": "http://collector:4318",
                "otlp_headers": "x-api-key = secret, x-team=core",
                "otlp_timeout": 5,
                "otlp_protocol": "http",
            }
        }))
    }

    #[test]
    fn disabled_telemetry_reads_no_further_setting() {
        let config = telemetry_config(&Settings(json!({"otel": {"is_enabled": false}}))).expect("valid");
        assert!(!config.is_enabled);
        assert_eq!(config.exporter_type, None);
    }

    #[test]
    fn a_full_configuration_is_accepted() {
        let config = telemetry_config(&enabled_settings()).expect("valid");
        assert!(config.is_enabled);
        assert_eq!(config.exporter_type, Some(ExporterType::Otlp));
        assert_eq!(config.otlp_timeout_secs, 5);
        assert_eq!(config.otlp_headers.get("x-api-key").map(String::as_str), Some("secret"));
    }

    #[test]
    fn an_unknown_exporter_type_is_an_error() {
        let settings = Settings(json!({
            "otel": {"is_enabled": true, "exporter_type": "datadog", "service_name": "s", "environment": "e"}
        }));
        let error = telemetry_config(&settings).expect_err("a closed set is enforced");
        assert!(matches!(error, PragentError::Config(_)));
        assert!(error.to_string().contains("datadog"));
    }

    #[test]
    fn an_unknown_protocol_is_an_error() {
        let settings = Settings(json!({
            "otel": {
                "is_enabled": true, "exporter_type": "otlp", "service_name": "s",
                "environment": "e", "otlp_endpoint": "http://c", "otlp_protocol": "carrier-pigeon",
            }
        }));
        assert!(matches!(telemetry_config(&settings), Err(PragentError::Config(_))));
    }

    #[test]
    fn otlp_without_an_endpoint_fails_closed() {
        let settings = Settings(json!({
            "otel": {"is_enabled": true, "exporter_type": "otlp", "service_name": "s", "environment": "e"}
        }));
        let config = telemetry_config(&settings).expect("valid");
        assert!(!config.is_enabled, "telemetry is disabled, not redirected");
    }

    #[test]
    fn a_missing_required_field_falls_back_to_disabled() {
        let settings = Settings(json!({"otel": {"is_enabled": true, "exporter_type": "console"}}));
        assert!(!telemetry_config(&settings).expect("valid").is_enabled);
    }

    #[test]
    fn endpoints_get_the_signal_path_exactly_once() {
        assert_eq!(
            signal_endpoint("http://collector:4318", "metrics"),
            "http://collector:4318/v1/metrics"
        );
        assert_eq!(
            signal_endpoint("http://collector:4318/v1/metrics/", "metrics"),
            "http://collector:4318/v1/metrics"
        );
    }

    #[test]
    fn headers_are_parsed_like_python() {
        let headers = parse_headers(" a = 1 , broken, b=2=3 ,,");
        assert_eq!(headers.get("a").map(String::as_str), Some("1"));
        assert_eq!(headers.get("b").map(String::as_str), Some("2=3"));
        assert_eq!(headers.len(), 2);
        assert!(parse_headers("  ").is_empty());
    }

    #[test]
    fn export_sends_one_payload_to_the_signal_endpoint() {
        let config = telemetry_config(&enabled_settings()).expect("valid");
        let transport = recording();
        let exporter = OtlpExporter::from_config(&config, transport.clone()).expect("otlp is configured");
        let metrics = Metrics::new();
        metrics.record_command("review", "github");
        metrics.record_tokens("review", "github", false, TokenType::Input, 42);
        exporter
            .export(&metrics.snapshot(), &Resource::from_config(&config))
            .expect("the transport accepts the payload");

        let sent = transport.sent.lock().expect("the recording lock");
        assert_eq!(sent.len(), 1);
        assert_eq!(sent[0].0, "http://collector:4318/v1/metrics");
        assert_eq!(sent[0].1.get("x-api-key").map(String::as_str), Some("secret"));

        let payload: Value = serde_json::from_slice(&sent[0].2).expect("the body is JSON");
        let metrics_json = &payload["resourceMetrics"][0]["scopeMetrics"][0]["metrics"];
        let names: Vec<&str> = metrics_json
            .as_array()
            .expect("metrics are a list")
            .iter()
            .map(|metric| metric["name"].as_str().expect("a name"))
            .collect();
        assert_eq!(names, vec!["pr_agent.commands", "pr_agent.ai_calls", "pr_agent.tokens"]);
        assert_eq!(metrics_json[0]["sum"]["dataPoints"][0]["asInt"], "1");
        assert_eq!(metrics_json[2]["sum"]["dataPoints"][0]["asInt"], "42");
        assert_eq!(metrics_json[0]["unit"], "{command}");
        let resource = &payload["resourceMetrics"][0]["resource"]["attributes"];
        assert_eq!(resource[0]["key"], "service.name");
        assert_eq!(resource[0]["value"]["stringValue"], "pr-agent");
    }

    #[test]
    fn a_disabled_configuration_cannot_build_an_exporter() {
        let config = TelemetryConfig::default();
        let error = OtlpExporter::from_config(&config, recording()).expect_err("disabled");
        assert!(matches!(error, PragentError::Config(_)));
    }
}
