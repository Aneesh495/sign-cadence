# Review, retain and delete

Start the [local studio](../../cadence/server.py) with `make demo`. Run the generated sample and save a revision. Choose **Save encrypted**, supply a passphrase of at least 12 characters and select 1–168 hours. Record the ID privately. Retention permission is independent from speech and download permission.

The [vault](../../cadence/vault.py) uses a per-record random salt, scrypt and AES-GCM. The encrypted record holds the review and source digest. The raw video, voice samples and passphrase are excluded. The record name and expiry are visible. Use **Saved reviews** after a restart to inspect the text.

Enter the ID and passphrase, choose **Delete**, then inspect again to confirm the record is gone. A wrong passphrase leaves the original record in place. An expired record is removed on access, startup or explicit purge.

```sh
.venv/bin/cadence purge .local
```

For a live recording, **Clear** discards the current page state and interrupts camera access. It leaves intentionally saved records until deletion or expiry. A download is outside the vault. Remove any copies that fall under a withdrawal separately. See the [restart and tamper tests](../../tests/test_vault.py).
