# Security policy

## Reporting a vulnerability

Report vulnerabilities privately through this repository's private vulnerability reporting (Security → Report a vulnerability). Do not open a public issue.

Include what is affected (version, component), how to reproduce it, and the impact you expect.

## What happens next

| Step | When |
|---|---|
| We confirm receipt | Within 2 working days |
| We rate it with CVSS v4.0 and tell you the rating | Within 5 working days |
| We fix it | Critical: 7 days. High: 30 days. Medium: 90 days. Low: next release |
| We publish an advisory and credit you if you wish | With or before the fix |

An actively exploited vulnerability is reported to the EU within 24 hours of our becoming aware of it, as the Cyber Resilience Act requires.

## Supported versions

| Version | Security updates until |
|---|---|
| 0.x (unreleased) | Each release is supported for at least five years from its release date |

## Scope

This policy covers every component in this repository: the `lnet` engine and CLI, its HTTP API, its prompt cache and the files it keeps on disk, the checkpoint loaders and tokenizers (which read model files as untrusted input), the Metal kernels, and the releases built from here. The threat model is `security/threat-model.md`.


This product is not for use in safety functions.
