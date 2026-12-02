# 📡 Market Intelligence Hub

*Master’s thesis · Skywise (Airbus)*

**Business problem.** Customer feedback sat in 6 unconnected channels and was exported by hand, so the Marketing Team saw account risk only after it happened.

**Approach.** Built alone, end to end, inside Google Workspace: 6 connectors → one master sheet → 5 models (entity resolution, rule-based sentiment, topic clustering, win/loss by fleet impact, market share) → one web app. Rules instead of a black box, for GDPR Article 22 explainability.

**Tools.** Google Apps Script, Salesforce, Qlik Sense, Power BI, ELT pipeline, Rule-based NLP

**Key findings**

- Full refresh in 2 min 38 s (target under 5 min)
- 97.5% field accuracy and 0.84 macro F1 on sentiment
- Task time −61% (80 s → 31 s), ease of use 4.1/5 from 6 users

_This was confidential company work at Skywise (an Airbus company), so only this summary is published._

[← Back to the portfolio deck](https://ttna82.github.io/portfoliodetranthingocanh/#hub)
