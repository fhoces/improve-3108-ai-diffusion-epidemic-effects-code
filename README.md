# Improvement of "Epidemic effects in the diffusion of emerging digital technologies: evidence from artificial intelligence adoption" (Dahlke, Beck, Kinne and others)

Research Policy, 2024, https://doi.org/10.1016/j.respol.2023.104917

**What was improved, and how it was checked: see the report, [IMPROVEMENT-REPORT.md](IMPROVEMENT-REPORT.md).**

This repository holds one improvement made by the census of quantitative analyses of AI and the US economy: Python code, written from the
paper by the census project, that goes from firm records, the AI classification of website paragraphs, the hyperlink network between firms
and sub-page text vectors to the exposure and network measures and the 13 logit models of Table 4, with tests on made-up files. Everything is
in `improved/`. It holds none of the authors' materials and no data.

## Where to get the original materials

- **The paper**: https://doi.org/10.1016/j.respol.2023.104917. The authors published their general web scraper, not the code or data of this analysis.
- **Firm records**: ORBIS (Bureau van Dijk), sold.
- **Website paragraphs, AI classification, hyperlinks and sub-page vectors**: assembled by the authors (ISTARI.AI webAI data), not public.
- Addresses in `improved/inputs/SOURCES.tsv`.

## Running

Python 3.11 with pandas, numpy, statsmodels and networkx; R with the sandwich package for one test. From `improved/`:

    python3 test/make_fixtures.py madeup                 # made-up firms, paragraphs, links and vectors
    python3 code/run_all.py madeup run                   # variables and Table 4
    python3 test/test_all.py code madeup run             # checks
    python3 test/plant_errors.py code madeup planted.txt # planted errors
