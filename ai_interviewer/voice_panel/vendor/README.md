# Vendored: Pipecat's JavaScript client

`pipecat-client.js` is one ES module holding `PipecatClient`
(`@pipecat-ai/client-js` 1.16.0) and `SmallWebRTCTransport`
(`@pipecat-ai/small-webrtc-transport` 1.11.2) with their dependencies, so the
voice panel needs no Node build. Both packages are BSD-2-Clause
([LICENSE](LICENSE)); the licences of everything bundled are listed in
[THIRD_PARTY_NOTICES](THIRD_PARTY_NOTICES), and the bundler keeps the
sources' licence comments at the end of the file.

To rebuild it (for a newer client version):

```bash
npm install @pipecat-ai/client-js @pipecat-ai/small-webrtc-transport esbuild
printf 'export { PipecatClient } from "@pipecat-ai/client-js";\nexport { SmallWebRTCTransport } from "@pipecat-ai/small-webrtc-transport";\n' > entry.js
npx esbuild entry.js --bundle --format=esm --minify --legal-comments=eof --outfile=pipecat-client.js
```
