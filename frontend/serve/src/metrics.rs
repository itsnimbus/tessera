//! Every registry's metrics as Prometheus text.

use crate::http::{Body, Response};

crate::endpoint!("GET", "/metrics" => |_| metrics());

pub(crate) fn metrics() -> Response {
    Response {
        status: 200,
        body: Body::Full {
            content_type: "text/plain; version=0.0.4",
            bytes: tessera_engine::metrics::text().into_bytes(),
        },
    }
}
