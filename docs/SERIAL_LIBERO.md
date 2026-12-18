# LIBERO-Pro serial campaign

This branch records the v3 **high** configuration. Earlier experiments using **max** had different author settings. A result obtained in one campaign should stay with its own manifest. This source release excludes credentials, model sessions, recordings, reset states, runtime files and per-session timeout exceptions.

## Protocol

The [task order](../proof/tasks_80.json) follows the [pinned Sym-Ex reference](https://github.com/wenbin08/sym-ex-on-liberopro/tree/bf93b63ef9809d2215e115b5241f1a32f347fad2). Run Object, Goal, Spatial and LIBERO-10, with swap then task for each ID. Collections 13/14 and 15/16 are the development/test pairs for swap and task. Keep a single author active. Save a memory snapshot before every condition, including Long. The next condition receives eligible development notes frozen before testing.

| Setting | Value |
| --- | --- |
| Author | DeepSeek V4.1 Flash 1017, high reasoning, provider default output limit |
| Automatic compaction | 250,000 tokens with a 1,000,000-token client accounting window |
| Observations | External and wrist RGB-D at 800 × 512, calibration, measured arm joints, SAM3 |
| Control | 7-D relative OSC commands at 20 Hz, 2,000 steps, no overall episode wall limit |
| Interactive budget | Up to 15 observation episodes and 8 physics probes on seeds 51–55 |
| Development scoring | Up to three candidates, five seeds each. Stop at 5/5 and break ties by earliest submission |
| Held-out scoring | Seeds 1–5. SR@1 measures the first program and SR@3 the development winner. Execute each frozen program once per seed and reuse the result if both programs coincide |

## Operator setup

1. Follow [the native setup guide](SETUP.md) for the host, LIBERO-Pro and its perturbation files. The campaign scripts use the checkout's `runtime/` tree. Use a dedicated checkout for each fresh campaign.
2. Install the compatible [ASPIRE LIBERO adapter](https://github.com/wenbin08/aspire-on-liberopro/tree/eb0adb4844cca9408b928c5a36b1531d65b72fd9) providing `cap_harness.libero`. Set `LIBERO_PRO_DATA` to the absolute path of `runtime/libero-pro`. Run the capture script under the adapter's Python for each task and variant. The retained `--serial-v2` flag names the reset file format. The v3 run uses it for both variants.
3. Provide a SAM3 segmentation service at `http://127.0.0.1:8114/segment`. It must accept the request format in [sam3.py](../services/libero_pro/sam3.py). Run the verifier with access to the adapter, simulator and service.
4. Prepare a DSH custom-chat installation and an immutable Docker worker image. Supply the private installation directory containing `agent-login.json` and `dsh-home/boundary.json` via `--login-source`. Set `RAX_FAIR_BASE_URL` to the same clean HTTPS base URL ending in `/v1` as the login. The default uses a reserved invalid domain. Keep the API key in the separate file referenced by the login. Set `RAX_PRIVATE_PATHS` to additional private locations separated by the system path separator.
5. Supply private `--simulator-env` JSON with only `LIBERO_PRO_PYTHON`, `LIBERO_PRO_SOURCE` and `LIBERO_PRO_DATA`. The scheduler resolves the data directory inside the checkout.

Example for the first reset file, using the adapter environment:

```bash
python scripts/prepare_libero_aspire_drawer_states.py --serial-v2 \
  --task libero_object_0 --variant swap \
  --output "$LIBERO_PRO_DATA/serial-campaign-v2/swap/libero_object_0.json"
```

After preparing all 80 reset files, set `RAX_SAM3_ENDPOINT=http://127.0.0.1:8114/segment` in the verifier environment. Run the verifier there, then initialize and launch from the checkout with the host environment:

```bash
python scripts/verify_libero_fair_campaign.py --serial-v2 --output runtime/verification.json
runtime/envs/host/bin/python scripts/init_libero_serial_campaign.py
runtime/envs/host/bin/python scripts/libero_fair_campaign.py run \
  --manifest runtime/fair-campaign/manifest.json --phase serial --parallel 1 \
  --login-source "$INSTALLATION_DIR" --simulator-env "$SIMULATOR_ENV_JSON"
```

The run command uses the configured paid model endpoint. The optional [SR@1 runner](../scripts/run_libero_sr_at_1.py) replays frozen first programs offline. The optional recording tool takes `RAX_RECORDING_REMOTE_ROOT` and `--ssh` for transfers. Do not commit any generated operator files.
