# Pinned by digest for reproducible builds.
# rust:1-slim-trixie (1.100.1)
FROM rust@sha256:5eca70fb3abeb9e4bc348cdb1200c533f55f7ce3c70958b09a6b4295c8430025 AS build
WORKDIR /src
COPY Cargo.toml Cargo.lock ./
# Dependencies first, so a source change does not rebuild them.
RUN mkdir src && echo 'fn main() {}' > src/main.rs && cargo build --release --locked && rm -rf src
COPY src ./src
RUN touch src/main.rs && cargo test --release --locked && cargo build --release --locked

# debian:trixie-slim
FROM debian@sha256:faa19aad47c2bab02ff384beff2e98af8a452d6a089015a639b502e123d48979
RUN mkdir -p /app/state && chown 10001:10001 /app/state
COPY --from=build /src/target/release/ml-water /app/ml-water
USER 10001:10001
WORKDIR /app
VOLUME /app/state
EXPOSE 8080
HEALTHCHECK --interval=60s --timeout=5s --start-period=10s CMD ["/app/ml-water", "healthcheck"]
ENTRYPOINT ["/app/ml-water"]
CMD ["serve"]
