# Zero-cost setup

Kavach runs on two free services. Set up as below, neither can charge you.

| Service | Billing | Used for | Worst case |
|---|---|---|---|
| `kavach-gemini` (Google AI Studio) | **None, ever** | Gemini / Gemma / Embeddings API key | HTTP 429 "quota exceeded", never a bill |
| Render (free web service) | **No payment method** | Hosting the gateway (Docker) | The service sleeps when idle, or is suspended until next month if free limits run out |

> **Golden rule:** never click "Set up billing" / "Upgrade" on the `kavach-gemini`
> project, and never add a payment method to the Render account.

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

## 2. Deploy on Render (free web service)

Only **one** teammate needs to do this. The service is defined in
[`render.yaml`](../render.yaml): a Docker web service on the free plan, in Singapore,
with `/healthz` as its health check.

1. Push the repository to GitHub. Render deploys from a Git repository, and every
   later push to that branch redeploys automatically.
2. Sign up at <https://render.com> with GitHub. **Do not add a payment method.**
3. In the Render dashboard choose **New → Blueprint** and pick the repository. Render
   reads `render.yaml` and asks for the two secrets:
   - `KAVACH_GEMINI_API_KEY`: a key from step 1. Before judging, switch it to the
     untouched demo key in the service's **Environment** settings.
   - `KAVACH_API_KEYS`: a long random string. Clients send it in the `X-API-Key`
     header. Without it, anyone who finds the URL can use up your Gemini quota.
     Generate one with:

     ```powershell
     python -c "import secrets; print(secrets.token_urlsafe(32))"
     ```
4. Confirm. The first build takes a few minutes. Then check the service URL:
   - `https://<your-service>.onrender.com/healthz` returns `"status":"ok"`.
   - `https://<your-service>.onrender.com/docs` shows the API. To try a `/v1`
     endpoint there, put your key in its `x-api-key` field.

If you would rather not use a Blueprint, **New → Web Service** works too: pick the
repository, the Docker runtime, the Free instance type and the Singapore region, set
the health check path to `/healthz`, and add the same three environment variables
as `render.yaml`.

**What the free plan means for Kavach:**

- **It sleeps.** After 15 minutes without traffic the service stops; the next request
  waits about a minute while it starts again. Open `/healthz` a few minutes before a demo.
- **Its disk is wiped** on every restart, redeploy or sleep. The quota budget file is on
  that disk, so Kavach's 80% budget count starts over each time. The Gemini key still
  cannot be charged; the worst case is HTTP 429.
- **750 free hours per month** for the whole Render workspace. That covers one service
  running all month, but other free services in the same workspace share the hours.
- **One small instance:** 0.1 CPU and 512 MB RAM, never more than one copy.

### Model Armor (not used)

Google Cloud Model Armor needs a Google Cloud project with an open billing account, so
Kavach runs without it. Leave `KAVACH_MODEL_ARMOR_ENABLED=false` (the default).

---

## 3. Checklist before judging

- [ ] `kavach-gemini` still shows **Free tier** with no billing account
- [ ] `config/models.yaml` limits copied from AI Studio today
- [ ] Demo key unused today (full daily quota) and set as `KAVACH_GEMINI_API_KEY` on Render
- [ ] Render account has **no payment method**
- [ ] `KAVACH_API_KEYS` is set on Render
- [ ] Service woken up (`/healthz` answers) a few minutes before the demo
- [ ] `GET /v1/quota` shows plenty of remaining budget
