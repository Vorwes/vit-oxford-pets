FROM rust:1.93-bookworm AS builder
WORKDIR /app

# Build dependencies first with stub sources so this layer is cached.
COPY Cargo.toml Cargo.lock ./
COPY core/Cargo.toml core/
COPY server/Cargo.toml server/
COPY wasm/Cargo.toml wasm/
RUN mkdir -p core/src server/src wasm/src \
    && touch core/src/lib.rs wasm/src/lib.rs \
    && echo "fn main() {}" > server/src/main.rs
RUN cargo build --release -p server

COPY core/src/ core/src/
COPY server/src/ server/src/
RUN touch core/src/lib.rs server/src/main.rs
RUN cargo build --release -p server

FROM debian:bookworm-slim
WORKDIR /app

COPY models/vit-pets-final/ /app/models/vit-pets-final
COPY --from=builder /app/target/release/server ./serving

ENV MODEL_PATH=./models/vit-pets-final

EXPOSE 3000
CMD ["./serving"]
