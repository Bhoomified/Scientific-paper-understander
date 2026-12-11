# Sample papers

The demo's "Try a sample" buttons load these arXiv papers. All three are licensed
[CC BY 4.0](http://creativecommons.org/licenses/by/4.0/) by their authors; they are unchanged.

| File | Paper | Authors | Licence |
|---|---|---|---|
| `2105.03011.pdf` (bundled) | A Dataset of Information-Seeking Questions and Answers Anchored in Research Papers (NAACL 2021), arXiv:2105.03011 | Dasigi, Lo, Beltagy, Cohan, Smith, Gardner | CC BY 4.0 |
| `2004.14974.pdf` (downloaded) | Fact or Fiction: Verifying Scientific Claims (EMNLP 2020), arXiv:2004.14974 | Wadden, Lin, Lo, Wang, van Zuylen, Cohan, Hajishirzi | CC BY 4.0 |
| `2004.15011.pdf` (downloaded) | TLDR: Extreme Summarization of Scientific Documents (Findings of EMNLP 2020), arXiv:2004.15011 | Cachola, Lo, Cohan, Weld | CC BY 4.0 |

Download the other two (the script re-checks each licence on arXiv and skips any paper that is not CC BY):

```bash
make samples
```
