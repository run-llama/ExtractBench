# Same PDF/OCR toolchain as the public ExtractBench Harbor tasks. Keep the
# runtime free of benchmark source, credentials, submissions and verifier data.
FROM node:22-bookworm-slim@sha256:bb1bfa8eeb0ecbb463fc52f1b689d147b73f53cc57ab6cf0d22eb27504e27070 AS cli
ARG CLI_PACKAGE
RUN npm install --global --no-audit --no-fund "$CLI_PACKAGE"

FROM python:3.12-slim-bookworm@sha256:44cf1793efa7c7a476bb0f2cff81443f4a072c90c1cb127e2924933daa3e8c64
RUN apt-get update && apt-get install -y --no-install-recommends \
    poppler-utils=22.12.0-2+deb12u3 tesseract-ocr=5.3.0-2 curl git ripgrep libstdc++6 \
    && rm -rf /var/lib/apt/lists/*
RUN pip install --no-cache-dir pymupdf==1.26.6 pypdf==6.4.0 pillow==12.0.0
COPY --from=cli /usr/local/ /usr/local/
ENV DISABLE_AUTOUPDATER=1 DISABLE_UPDATES=1 HOME=/home/agent
RUN useradd --create-home --uid 10001 agent && mkdir /app && chown agent:agent /app
WORKDIR /app
USER agent
