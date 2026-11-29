#!/usr/bin/env bash
set -e

REMOTE_URL="https://github.com"

echo "==> Setting remote origin to ${REMOTE_URL}..."
if ! git remote get-url origin >/dev/null 2>&1; then
    git remote add origin "${REMOTE_URL}"
else
    git remote set-url origin "${REMOTE_URL}"
fi

echo "==> Pushing to GitHub..."
git push -u origin main
echo "==> Done! Check https://github.com"
