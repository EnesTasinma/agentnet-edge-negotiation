# Linux container used to check the application-level link emulator against
# kernel-level emulation with tc-netem. See scripts/netem_validate.sh.
FROM python:3.12-slim
RUN apt-get update \
 && apt-get install -y --no-install-recommends iproute2 \
 && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY agentnet ./agentnet
COPY scripts ./scripts
CMD ["bash", "scripts/netem_validate.sh"]
