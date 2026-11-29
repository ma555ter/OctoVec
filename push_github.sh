#!/usr/bin/env bash
set -e

REPO_USER="ma555ter"
REPO_NAME="OctoVec"
REMOTE_URL="https://github.com{REPO_USER}/${REPO_NAME}.git"

echo "==> Checking git status..."
git status -s

if command -v gh >/dev/null 2>&1; then
    echo "==> GitHub CLI (gh) detected. Creating/pushing ${REPO_USER}/${REPO_NAME}..."
    if ! git remote get-url origin >/dev/null 2>&1; then
        gh repo create "${REPO_USER}/${REPO_NAME}" --public --source=. --remote=origin --description "Fano-Octonion & Klein Bottle Vector Search Engine in pure x86-64 AVX2 assembly" --push
    else
        git push -u origin main
    fi
else
    echo "==> Setting remote origin to ${REMOTE_URL}..."
    if ! git remote get-url origin >/dev/null 2>&1; then
        git remote add origin "${REMOTE_URL}"
    else
        git remote set-url origin "${REMOTE_URL}"
    fi
    echo "==> Make sure empty repo https://github.com{REPO_USER}/${REPO_NAME} exists on GitHub, then pushing..."
    git push -u origin main
fi

echo "==> Done! Check https://github.com{REPO_USER}/${REPO_NAME}"
