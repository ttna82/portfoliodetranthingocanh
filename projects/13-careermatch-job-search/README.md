# 💼 CareerMatch: Job Search Engine

*Group project · Web Analytics*

**Business problem.** Job seekers face hundreds of near-identical offers. Which skills does the market ask for, and which offers best match a candidate's profile?

**Approach.** Scraped job offers cleaned and de-duplicated by title and company. Text mining in French and English (stop words, custom stop list) for a keyword cloud, the top 20 terms and the top 10 locations. A vector space model then scores every offer against a free-text query with cosine similarity and returns the 10 best matches as a match percentage.

**Tools.** R, tm, wordcloud, ggplot2, dplyr, proxy (cosine similarity)

## Code

> **📂 Dataset needed (not included).** Upload into this project's `data/` folder:
>
> - `data/Data good.xlsx`


[`code/careermatch.R`](code/careermatch.R)

**How to run**

```r
# run from the project folder, with the data file in data/
source("code/careermatch.R")   # installs missing packages automatically
```

Change `user_query` in section 4 to search for another profile.

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/)
