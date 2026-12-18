"""MCP_CONTRACT.json and MCP_SESSION.md: the session's tool contract in the workspace."""
import json
from pathlib import Path

from services.mcp_contract import Contract


def describe(contract: Contract, options=frozenset()) -> str:
    localization = "[object-localization](.agents/skills/object-localization/SKILL.md)"
    if contract.observation.geometry:
        geometry = f"RGB images, depth and camera calibration are supplied; get metric positions with {localization}."
    else:
        geometry = f"Only RGB images and measured robot state are supplied; locate objects with {localization}."
    if contract.sam3:
        geometry += (" Call `libero_segment` with the current camera, observation_step_id and a short text "
                     "description to obtain SAM3 masks, scores and pixel boxes. It uses that camera's RGB, "
                     "advances no robot steps and may return no matches. Your frozen program can call it too. "
                     "Decode reply['content'][mask['content_index']]['data'] as a base64 PNG; pixels equal "
                     "to 255 belong to the predicted instance.")
        if contract.observation.geometry:
            geometry += (" To localize it in 3D, select interior mask pixels and call `libero_pixel_to_position` "
                         "on the same camera and observation step.")
    environments = ''
    if contract.environments > 1:
        environments = (f"Exploration has {contract.environments} environments; environment-scoped tools take "
                        "`env_id`; see [multi-env-exploration](.agents/skills/multi-env-exploration/SKILL.md). "
                        f"Up to {contract.subagent_cap} subagents may run at once.")
    elif contract.subagent_cap:
        environments = (f"Up to {contract.subagent_cap} subagents may run at once; see "
                        "[multi-agent-exploration](.agents/skills/multi-agent-exploration/SKILL.md).")
    role_line = {'live-copy': 'one live episode',
                 'formal-worker': 'one held-out formal episode',
                 'exploration': 'exploration'}[role(contract, options)]
    tools = sorted(contract.tool_names | ({'status'} if 'formal-episode' in options else set()))
    listing = ("Tools: " + ", ".join(f"`{name}`" for name in tools)
               + ". The live tool schemas give arguments and limits.")
    robot_status = contract.bench.status_tool
    if 'status' in tools and robot_status in tools:
        reports = ("this episode's limits and what you carried" if 'formal-episode' in options else
                   "budgets, bundles and episode state" if contract.bundle_tools else
                   "budgets, episode state and the carried folders")
        listing += f" `status` reports {reports}; `{robot_status}` reports the live robot and episode."

    if contract.matched_development and contract.phase == 'exploration':
        physical = ("or `physical` for up to eight fresh robot interaction episodes. Either kind accepts "
                    "an optional integer `seed` from 51 through 55. Omit it to cycle through the five scenes "
                    "by the episode number within that kind. Check both budgets in `status`. "
                    if contract.selectable_probe_seeds else
                    "or `physical` for up to six fresh robot interaction episodes. The host chooses their "
                    "scenes and tracks both budgets separately in `status`. ")
        listing += ("\n\nYour matched development protocol applies to every tool and development script. "
                    "Call `start_episode` with kind `observe` for up to 15 fresh observation-only episodes "
                    + physical + "In an observation episode, "
                    "all motion is disabled. Register up to three immutable controller projects, one at "
                    "a time. For each, call `rehearse` once to run that frozen program independently on "
                    "the same five development scenes. Use the results to revise the next candidate. "
                    "A five-success sweep ends selection early. Otherwise complete all three candidates. "
                    "Submit the candidate with the most successes, earliest registration on a tie. "
                    "After submission end your turn. The host runs only the selected program on held-out scenes.")

    return (f"# Session tools\n\nRole: {role_line}. "
            f"Observation profile: {contract.observation_profile}.\n\n"
            + "\n\n".join(part for part in (geometry, environments, listing) if part) + "\n")


def role(contract, options=frozenset()):
    """Which agent reads this workspace, beyond the MCP phase."""
    if 'formal-episode' in options:
        return 'live-copy'
    return 'formal-worker' if contract.phase == 'isolated' else 'exploration'


def manifest(contract, options=frozenset()):
    """The MCP contract plus this workspace's role and its exact tool list."""
    return {**contract.manifest(), 'role': role(contract, options),
            'tools': sorted(contract.tool_names | ({'status'} if 'formal-episode' in options else set()))}


def write_contract(workspace, contract, options=frozenset()):
    workspace = Path(workspace)
    (workspace / "MCP_CONTRACT.json").write_text(json.dumps(manifest(contract, options), indent=2) + "\n")
    (workspace / "MCP_SESSION.md").write_text(describe(contract, options))
