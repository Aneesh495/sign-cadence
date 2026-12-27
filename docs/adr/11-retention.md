# Limit durable state to encrypted reviews

## Context

A source video and its captions can identify a signer. Durable storage should require an additional consent decision.

## Decision

Use an opt-in review record with scrypt, a fresh salt and AES-GCM. Bind the record identifier and expiry header as associated data. Serialize updates with a directory lock and publish complete files with a hard link.

## Consequences

The passphrase is required for access and direct deletion. Expiry is enforced on access or purge. Removing a record cannot recall downloaded copies or guarantee erasure from filesystem snapshots.

[Implementation](../../cadence/vault.py) · [Editable diagram](../diagrams/11-retention.dot) · [Rendered diagram](../diagrams/11-retention.svg)
