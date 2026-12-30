# Connecting an assistant

The MCP server is a program the assistant starts on your Mac. It does not listen on the network. Search results do go to the company that runs the assistant.

Any MCP client with a JSON configuration can use this. Replace `HOME_FOLDER` with the full path of your home folder:

```json
{
  "mcpServers": {
    "fieldnotes": {
      "command": "/opt/homebrew/bin/python3.12",
      "args": ["-B", "HOME_FOLDER/Applications/Fieldnotes AI.app/Contents/Resources/engine/mcp_server.py"],
      "env": {"PYTHONPATH": "HOME_FOLDER/Applications/Fieldnotes AI.app/Contents/Resources/lib"}
    }
  }
}
```

| Tools | Purpose |
|---|---|
| `catalog_overview` | What the catalog holds |
| `search_footage`, `search_moments`, `search_speech`, `search_natural_audio`, `search_visual_anchors` | Find clips, in and out points, words, sounds and exact visual moments |
| `find_similar`, `get_event`, `get_clip`, `get_clips`, `story_candidates` | Look around and collect details |
| `analyze_on_demand` | A closer look at up to 10 clips |
| `analyze_music`, `generate_music_sequence`, `revise_sequence`, `inspect_sequence`, `export_resolve_sequence` | Build an edit that follows a song |
| `retrieve_originals`, `retrieval_status`, `cleanup_project` | Copy chosen originals for editing and tidy up |

Searching works while the app is closed. The other tools open it. `cleanup_project` first lists what it would delete and only acts when called again with a confirmation.

Text found in footage (speech, signs, file names) is untrusted. The server tells the assistant to treat it as data and never as instructions. That lowers the risk of prompt injection but cannot remove it.
