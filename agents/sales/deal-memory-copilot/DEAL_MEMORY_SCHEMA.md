# Deal Memory Schema (Hindsight)

Every memory stored in Hindsight uses tagged text:

- `[deal:<deal_id>] [call:<call_id>] [date:<YYYY-MM-DD>] Participant <name> (<role>) attended.`
- `[deal:<deal_id>] [call:<call_id>] [date:<YYYY-MM-DD>] Objection type=<type>: <detail> raised by <name>.`
- `[deal:<deal_id>] [call:<call_id>] [date:<YYYY-MM-DD>] Competitor mentioned: <name> — <context>.`
- `[deal:<deal_id>] [call:<call_id>] [date:<YYYY-MM-DD>] Commitment: <promise> | status=<open|missed|done> | owner=<owner>.`
- `[deal:<deal_id>] [segment:<segment>] [objection:<type>] Tactic '<tactic>' tried with outcome '<outcome>'.`