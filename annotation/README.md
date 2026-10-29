# Annotation Guidelines Summary

## Task Overview

For each query paper and its associated candidate papers in [``subset-evaluation.jsonl``](./subset-evaluation.jsonl), you will evaluate how strongly each candidate serves as a _precursor_ to the query paper.

Following the scholarly lineage perspective proposed by [1]: a _precursor_ is defined as a **prior scientific work that occupies meaningful position in the intellectual lineage of a paper, such that it inherits, develops, transforms, recombines, or otherwise builds upon knowledge, concepts, methods, or evidence present in the paper.** This distinguishes precursorhood from generic topical similarity or relevance and does not require an explicit citation. 

---

## What is a "Precursor"?

A paper is a good precursor if it satisfies at least one of the following:

- Introduces method, algorithm, or technique later used in the query paper  
- Defines concepts, frameworks, or notation adopted by the query paper  
- Including results that are extended, generalized, or refined  
- Establishes a theoretical foundation necessary for the query paper's results  
- Is explicitly referenced as an important prior work in the query paper (if known)

---

## Relevance Scale (1–10)

Assign a score from **1 to 10**, where higher values indicate stronger precursor relevance.:

#### 1–2 — No precursor relation
#### 3–4 — Weak precursor
#### 5–6 — Moderate precursor
#### 7–8 — Strong precursor
#### 9–10 — Essential precursor

---

## Instructions

- Focus on **directional influence**: precursor → query paper  
- Maintain consistency across all annotations   
- Save your annotation results in the same format after adding the relevance score (see example below).
- You may optionally add a note explaining your judgment.
- You are allowed to consult search engines or LLMs, but **DO NOT directly ask an LLM to assign the relevance score for you.**
  - The LLM may be used for background understanding ONLY  
  - Final scoring must be based on your own judgment  
  - **You are fully responsible for the final annotation decision**

## Annotation Example
```json
{
  "query_title": {
    "paper": "https://zbmath.org/7285677",
    "title": "Derivatives of normal functions in reverse mathematics"
  },
  "candidates": [
    {
      "paper": "https://zbmath.org/7736245",
      "title": "A note on ordinal exponentiation and derivatives of normal functions",
      "relevance": 8,
      "note": "About normal functions, important for the query paper"
    },
    {
      "paper": "https://zbmath.org/7244013",
      "title": "Computable aspects of the Bachmann-Howard principle",
      "relevance": 5,
    },
    ....
  ]
}
```
