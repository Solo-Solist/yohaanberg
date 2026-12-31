# ADR 0067: P4 live choices (login and API)

- Status: Accepted (2026-12-30)
- Scope: choices made while building P4-11: `bt/terminal/login.py`, `bt/jobs/login.py`, the JSON pages in `bt/terminal/app.py`, `bt/api/`, the secret `bt_login_key`.

## Decisions

1. **One code a day, no accounts, no roles.** The spec has four roles; there is one trader. Six digits from an authenticator app (TOTP, [RFC 6238](https://rfc-editor.org/rfc/rfc6238.html)) open the terminal until 06:00 of the next morning, when the login at Kite ends too. The code of the half minute before and after is taken as well, none twice, and after five wrong ones none for ten minutes, with a P2 message.
2. **No passkey yet.** The spec wants one first and TOTP as the way back. A passkey belongs to a name with HTTPS; an address in the VPN cannot have one ([web.dev](https://web.dev/articles/webauthn-rp-id)). With the server (P4-01) it can be added next to the code.
3. **Without a key only this machine gets an answer.** `python -m bt.api` on the trader's own computer needs no setup, and nobody else sees a book by accident. A request that came through a proxy is never one of this machine. The API now listens on this machine only unless `BT_API_HOST` says otherwise, and in Docker there is always a key (`make dev-secrets` makes one).
4. **To go on after a stop takes a code of its own**, typed into the same form (the step-up of the spec). To stop never does. The code is asked for last, so a form with a mistake does not use it up.
5. **The login is a signed cookie,** nothing is stored. It is not readable for scripts, not sent from other sites, and only over HTTPS once there is HTTPS. A new key ends every login and every token at once. `python -m bt.jobs.login new` prints the key and its picture for the phone (`segno`, a small library without dependencies).
6. **The API is the pages as JSON.** `GET /api/v1/books` and `GET /api/v1/books/BOOK/PAGE`, with the same queries as the page (`?session=`, `?symbol=`). It is what the template of the page gets, so nothing is defined twice, and a page that changes changes its JSON. Times are ISO 8601 with +05:30, errors are RFC 9457. A script sends a token of `python -m bt.jobs.login token --days 30`: it can read and nothing else.
7. **No WebSocket.** The watch writes prices down once a minute (ADR 0064) and an open page looks for them every 30 seconds. A stream comes with prices that need one.
8. **No page of documentation** (`/api/docs`): it would load a script from another site and run it next to the terminal.

The table of the spec (11 s6) and where each part is:

| Spec | Here |
|---|---|
| `/auth/login`, `/auth/stepup`, `/auth/logout` | `/login`, the code field of the form, `/logout` |
| `/health`, `/health/deps` | the same, without a login: they say nothing about a book |
| `/signals` | `SIG`, `SIG?symbol=INFY` |
| `/signals/verify` | the button on HLTH and the nightly `bt.jobs.anchor_logs` |
| `/targets` | `TGT`, `TGT?session=2026-06-02` |
| `/positions`, `/pnl`, `/risk/summary`, `/recon`, `/alerts`, `/jobs` | `POS`, `PNL`, `RISK`, `RECON`, `RISK`, `HLTH` |
| `/kill` | the form on RISK (K5) and its end |
| `/cmd` | `/go?q=` |
| `/intents`, `/approvals`, `/orders` | none: the trader places every order (R21). Tickets are `TKT`, trades `EXEC` |
| `/securities`, `/bars`, `/quotes`, `/chain` | with the charts (P8-03) and options (P7) |
| `/events`, `/docs`, `/explain`, `/llm` | with the text layer (P5) |

## Not met

- The code is the only proof. Who has the phone, or the key, is the trader; the VPN is the other lock.
- Plain HTTP until the server has a name and a certificate (P4-01): use it on this machine or inside the VPN.
- Logging out clears the browser. A cookie that was copied before works until 06:00, or until there is a new key.
- After five wrong codes the trader waits ten minutes too. An open page and the jobs of the command line go on working.
- Latency was measured on the machine itself, not over the VPN.

## Evidence

- Acceptance (reads in under 150 ms, a command in under 100 ms, 95 of 100): a book of 250 positions with 750 shares scored and planned, 100 requests for each page: at most 75 ms for a page, 95 ms for its JSON (554 KB), 11 ms for a command. The objects of the start are left out of the garbage collection (`gc.freeze`); before that the two largest pages took 190 ms now and then.
- In Chromium: the login, a wrong code, the end of a stop with a used and a fresh code, and a page that was open when its login ended.
- In the Docker stack behind Caddy: `test_the_terminal_asks_for_a_code_through_caddy`; the picture of the key was read back with OpenCV.
- `tests/unit/terminal/test_login.py`, `tests/integration/test_terminal_api.py`: 114 deliberate errors in the code, every one caught by a test.
