# Repository instructions

## Language

Write project documentation and code comments in English by default. Use another language when explicitly requested.

## Design review for bugfixes and features

For bugfixes and new features, read and follow `/Users/shunqiwang/.codex/skills/design-before-implementation/SKILL.md`. Write a design that takes at most fifteen minutes to read, present it for user review, and obtain approval before implementation. Reuse existing approval for the same design and scope. Pure investigation, code review, and document maintenance do not require implementation approval. Follow an explicit user instruction to waive this process for a particular task.

## Inference implementation

For changes to scheduling, KV management, model loading, backends, backend dependencies or streaming, follow the [rust-llm-engine-development skill](.agents/skills/rust-llm-engine-development/SKILL.md). Select the relevant regression checks and report any unverified device or model paths.
