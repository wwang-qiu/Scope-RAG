# Third-party notices

`src/scope_rag/retrieval/adaptive.py` and `src/scope_rag/retrieval/self_rag.py`
adapt the rule-based complexity routing and bounded retrieve/grade/rewrite loop
from the local Adaptive-RAG reference project (`app/retrieval/adaptive.py`,
`self_rag.py`, and `query_rewrite.py`). Scope filters, provenance verification,
evidence assembly, API integration and session storage use this repository's interfaces.
No reference-project evaluation scores are attributed to Scope-RAG.

The original MIT notice is reproduced below as required for reused code:

MIT License

Copyright (c) 2026 JEen-wang

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
