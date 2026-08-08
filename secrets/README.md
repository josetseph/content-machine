# Local secrets (gitignored)

Put YouTube OAuth files here:

| File | Source |
| :--- | :--- |
| `client_secret.json` | Google Cloud Console → APIs & Services → Credentials → OAuth client (Desktop) → Download JSON |
| `youtube_token.json` | Created automatically on first `content-machine upload` (browser login) |

If upload fails with `invalid_grant` / expired token:

```bash
content-machine upload "$PROJECT" --reauth
```

Never commit these files.
