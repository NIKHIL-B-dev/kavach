# Zero-cost setup

Kavach runs on two free services. Set up as below, neither can charge you.

| Service | Billing | Used for | Worst case |
|---|---|---|---|
| `kavach-gemini` (Google AI Studio) | **None, ever** | Gemini / Gemma / Embeddings API key | HTTP 429 "quota exceeded", never a bill |
| SnapDeploy (free tier) | **No card needed** | Hosting the gateway (Docker container) | The container sleeps when idle, or stops until the free hours refresh |

> **Golden rule:** never click "Set up billing" / "Upgrade" on the `kavach-gemini`
> project, and stay on SnapDeploy's free tier (no plans or hour packs).

---

## 1. Gemini API key (free tier, no card)

Each teammate does this with their **own** Google account (quota is per project).

1. Open <https://aistudio.google.com> and sign in.
2. Go to **Get API key → Create API key → Create in a new project**. Name it `kavach-gemini`.
3. On the projects/usage page, confirm the project shows **Free tier** with no billing account.
4. Open **Rate limits** for that project and copy the real numbers for the models you
   plan to use into [`config/models.yaml`](../config/models.yaml) (target, judge,
   embedding, attacker). Kavach only spends 80% of each limit.
5. Copy `.env.example` to `.env` and paste the key into `KAVACH_GEMINI_API_KEY`.
   `.env` is git-ignored; never paste the key into `.env.example`, code, chat or
   screenshots (`.env.example` is committed).
6. Keep `KAVACH_LIVE_LLM=false` during development. Turn it on only for real benchmark
   runs and the demo.

**Team rule:** everyone develops with their own key. Keep one untouched key as the
**demo key** so its daily quota is full on judging day. Do not write code that rotates
keys to dodge limits; that breaks Google's terms.

**Privacy:** free-tier prompts may be used by Google to improve its products. Kavach's
demo data is synthetic (fake customers, fake PII, fake secrets), so nothing real is sent.

---

## 2. Deploy on SnapDeploy (free tier)

Only **one** teammate needs to do this. SnapDeploy builds the repository's
[`Dockerfile`](../Dockerfile) exactly as written (for ARM64; every Kavach dependency
has ARM64 builds) and gives the container its own HTTPS address.

1. Push the repository to GitHub.
2. Sign up at <https://snapdeploy.dev> with GitHub. No card is needed.
3. Create a container from your GitHub repository. Private repositories work.
4. Set the container's **port to `8080`**.
5. Add these environment variables in the SnapDeploy dashboard (never in the image):
   - `KAVACH_GEMINI_API_KEY`: a key from step 1. Before judging, switch it to the
     untouched demo key.
   - `KAVACH_API_KEYS`: a long random string. Clients send it in the `X-API-Key`
     header. Without it, anyone who finds the URL can use up your Gemini quota.
     Generate one with:

     ```powershell
     python -c "import secrets; print(secrets.token_urlsafe(32))"
     ```
   - `KAVACH_LIVE_LLM`: `true`, so the deployed demo uses the Gemini judge.
6. Deploy. The first build takes a few minutes. Then check your container's address:
   - `/healthz` returns `"status":"ok"`.
   - `/docs` shows the API. To try a `/v1` endpoint there, put your key in its
     `x-api-key` field.

SnapDeploy's health check may probe `/` instead of `/healthz`; Kavach answers both
with HTTP 200.

**What the free tier means for Kavach** (from
<https://snapdeploy.dev/docs/free-tier>; check there if something behaves differently):

- **It sleeps, and only a browser wakes it.** After about 15 minutes without traffic the
  container stops. A visit in a web browser starts it again in 60 to 90 seconds; API
  calls from scripts, `curl`, CI or another app do **not** wake it. Before a demo, open
  `/healthz` in a browser and wait until it answers.
- **Deploys are limited:** 5 in any 12 hours, up to 10 a day, and failed attempts count.
  Every push to the connected branch deploys, so push finished work in one go.
- **100 container-hours a month** for the whole account. Sleeping time does not count.
- **Its disk is wiped** on every redeploy, restart and wake. The quota budget file is on
  that disk, so Kavach's 80% budget count starts over each time. The Gemini key still
  cannot be charged; the worst case is HTTP 429.
- **One small container:** 0.25 vCPU and 512 MB RAM, in AWS US East.
- **100 requests a minute per IP address**; above that SnapDeploy returns HTTP 429 for
  10 minutes.
- **Deploy-on-push pauses** after 15 days without signing in to SnapDeploy.

### Model Armor (not used)

Google Cloud Model Armor needs a Google Cloud project with an open billing account, so
Kavach runs without it. Leave `KAVACH_MODEL_ARMOR_ENABLED=false` (the default).

---

## 3. Checklist before judging

- [ ] `kavach-gemini` still shows **Free tier** with no billing account
- [ ] `config/models.yaml` limits copied from AI Studio today
- [ ] Demo key unused today (full daily quota) and set as `KAVACH_GEMINI_API_KEY` on SnapDeploy
- [ ] `KAVACH_API_KEYS` is set on SnapDeploy
- [ ] Container-hours left this month (SnapDeploy dashboard)
- [ ] Container woken in a browser (`/healthz` answers) a few minutes before the demo
- [ ] `GET /v1/quota` shows plenty of remaining budget
