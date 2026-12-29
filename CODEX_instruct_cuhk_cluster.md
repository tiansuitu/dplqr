# Codex instructions for the dplqr project

Read this before writing Python anywhere in this `dplqr` project.
You draft the code and may run a small smoke test on the local computer.
Do not write cluster login, upload, or job-submission commands.

## Python 3.9

Write code that runs on Python 3.9.

Do not use `hashlib.file_digest`, or other features added after Python 3.9.
For a file SHA-256, hash the file in chunks with `hashlib.sha256()`.

## Parallel design

Write simulation code so separate runs can be launched later, one independent piece at a time, such as one sample size and one replication.

Use one output folder for the whole experiment. Inside it, store each piece separately, for example `n_1000/replication_000`.
Do not create a separate top-level output folder for every replication.

A new script should let the caller choose:
- which sample sizes to run
- which replication indices to run
- which output directory to write
- CPU, with one worker unless asked otherwise

Parallel runs may share that one output folder only if each run writes its own sample-size and replication subfolder.
Do not lock the whole output folder, because that prevents parallel runs from sharing it.
Do not have parallel runs rewrite the same shared file.
Print progress with the sample size, replication, and step.

Later analysis code should read this one output folder.
If results need to be combined, write a separate combine script that reads the subfolders inside it.
