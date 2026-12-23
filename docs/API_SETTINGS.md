# Custom model API

Open **Custom model API** in the AI panel to configure a provider for local use. Enter the provider's HTTPS base address and either type a model ID or choose **Fetch model list**. **Check fields** validates the format locally. **Fetch model list** sends an authenticated HTTPS request to the selected provider. A change of host, scheme or port clears the previous credential from the editor. A path change on the same HTTPS origin retains it.

Applying settings saves them in the local application configuration. Windows protects the API key using DPAPI. The non-Windows fallback uses reversible Base64 encoding, which does not encrypt the key. Closing or cancelling the dialog preserves the previous session. The editor masks keys by default and keeps credentials out of project files. When a base address contains the entered key, validation rejects it. The client rejects redirects and verifies TLS certificates.

## What is sent

| User action | Data sent to the selected service |
| --- | --- |
| Run Agent in local mode | No model request. |
| Run Agent in API mode | Prompt, tool definitions and project structure. Attaching a frame also includes the image. Voice transcription is a separate opt-in. |
| Fetch the model list | Credentials in the protocol's authentication header and the catalog request. |
| Approve API routing for a movie edit | The reviewed editing request and protocol fields. |
| Approve a dialogue plan | The reviewed local transcript excerpts and planning context. |
| Approve a visual plan | The reviewed sample stills, represented as JPEG images, and planning context. |

Movie planning presents its own confirmation before the corresponding request. Review the destination and displayed payload each time. The offline editor remains available without credentials. The controlled local Agents preview uses a separate test-model adapter.

Python keeps session data in process memory. Closing a dialog drops its references; the operating system and interpreter determine when memory is reclaimed.
