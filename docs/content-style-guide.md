# Blog Content Style Guide

Use this guide when writing or revising posts. Copy `docs/post-template.md` as
the starting point for every new post.

## Front matter

Use this order and formatting:

```yaml
---
title: "Descriptive Title"
date: 2026-01-01
categories: [AI and ML]
tags: [machine-learning, reinforcement-learning, q-learning]
description: One-sentence summary of the post.
math: false
comments: true
---
```

Rules:

- `date` must use zero-padded `YYYY-MM-DD` and match the post filename.
- `title` should be direct and descriptive. For series posts, use a consistent
  pattern such as `"Reinforcement Learning with Q-Learning (Part 3)"`.
- `tags` use lowercase kebab-case (`machine-learning`, not `Machine-Learning`).
- `categories` uses title case (`AI and ML`, `Finance`, `iOS Development`).
- `description` is required and should be one clear sentence.
- Set `math: true` only when the post uses LaTeX math.
- Use `comments: true` explicitly for posts that should accept comments.

## Article structure

Every tutorial post should contain:

1. A short introduction stating what the reader will learn.
2. Prerequisites and environment/version information.
3. Main explanation broken into focused sections.
4. Complete, runnable code for each major step.
5. Actual output, plot, screenshot, or evaluation result.
6. Key takeaways.
7. References and, for multi-part posts, links to adjacent parts.

Do not end a post mid-explanation. If a topic needs more than one post, state
the series plan in the introduction and finish each part with a clear takeaway.

## Code blocks

- Always use fenced code blocks with a language tag (`python`, `bash`, `text`).
- Do not indent code inside fences. The first line should start at column 1.
- Prefer one complete block per logical step instead of many one-line fences.
- Include only the code needed to explain the step. Link to a repository or gist
  for the full program when the script is very long.
- Pin or state dependency versions for tutorials that depend on fast-moving
  libraries.
- Code shown in the post must run as written, or be clearly marked as a partial
  excerpt.

Example:

````markdown
```python
import numpy as np

values = np.array([1, 2, 3])
print(values.mean())
```
````

## Math and notation

- Use LaTeX math (`$...$` or `$$...$$`) instead of HTML tables and `<sup>` tags.
- Define notation the first time it appears.
- Use consistent variable names between prose, equations, and code.
- Double-check derivatives, subscripts, superscripts, and layer indices.

## Images and assets

- Store post images under `assets/images/<post-slug>/`.
- Use descriptive alt text, never `Alt text` or an empty alt attribute.
- Add a short caption below each figure.
- Commit images locally instead of hotlinking external image hosts.
- Compress large images before committing.

Example:

```markdown
![Training loss decreasing over 20 epochs](/assets/images/ann/training-loss.png)

*Figure 1: Training loss decreases steadily after epoch 5.*
```

## Writing style

- Use plain Markdown instead of raw HTML (`<br>`, `<div align="center">`,
  `<img>`).
- Use consistent `##` section headings without decorative emoji markers.
- Keep paragraphs short and explain why before showing how.
- Use American English spelling consistently and run a spell check before
  publishing.
- Prefer concrete results over vague claims.

## Series posts

For multi-part posts:

- Use a consistent title pattern across all parts.
- Link to the previous and next part at the bottom of each post.
- Include a short recap of what the previous part covered.
- Keep code shared between parts consistent, or link to the shared file instead
  of duplicating it.

## Pre-publish checklist

- [ ] Front matter follows the conventions above.
- [ ] Introduction states the goal and prerequisites.
- [ ] All code fences have a language tag and no extra indentation.
- [ ] All code snippets are complete, runnable, or clearly marked as excerpts.
- [ ] Outputs and figures are shown with captions and descriptive alt text.
- [ ] Images are local and stored in the correct `assets/images/` directory.
- [ ] All links are valid.
- [ ] Spelling and grammar are checked.
- [ ] Post ends with takeaways and references.
- [ ] Series links are present when applicable.
