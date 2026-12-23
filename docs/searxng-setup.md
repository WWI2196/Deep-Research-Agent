# SearXNG setup

The agent searches through your own SearXNG instance. It needs no API key.

Create `~/searxng/docker-compose.yml`:

```yaml
services:
  searxng:
    image: searxng/searxng:latest
    ports:
      - "127.0.0.1:8080:8080"
    environment:
      - GRANIAN_HOST=0.0.0.0   # also works on machines without IPv6
    volumes:
      - ./config:/etc/searxng
    restart: unless-stopped
```

Create `~/searxng/config/settings.yml`:

```yaml
use_default_settings: true
server:
  secret_key: "replace-with-a-long-random-string"   # openssl rand -hex 32
  limiter: false      # only safe because the port is bound to 127.0.0.1
search:
  formats:
    - html
    - json            # required, and off by default
```

Start it and check that JSON works:

```bash
cd ~/searxng && docker compose up -d
curl "http://127.0.0.1:8080/search?q=test&format=json"
```

| Problem | Cause |
|---|---|
| HTTP 403 | `json` is missing under `search.formats`. Add it and run `docker compose restart`. |
| Connection refused | The container is not running. See `docker compose logs`. |
| Empty results | Search engines are limiting your address. Wait, or enable other engines in `settings.yml`. |

If SearXNG runs elsewhere, set `SEARXNG_BASE=http://host:port` before starting the agent.
