FROM alpine:3.19

# Install build essentials and CMake
RUN apk add --no-cache \
    build-base \
    cmake \
    git \
    bash

# [Optional] Install additional packages as needed
# RUN apk add --no-cache <your-package-list-here>

# Set up a non-root user (optional, for dev containers)
RUN adduser -D vscode
USER vscode

WORKDIR /workspace
