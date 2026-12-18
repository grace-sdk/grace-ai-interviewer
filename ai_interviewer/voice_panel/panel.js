// The call with the interviewer: connect, hear it, see what was said.
//
// Talks to the bot process that serves this page (the Pipecat runner): the
// session is started at /start and the audio goes peer-to-peer over WebRTC.
// What the panels show are the RTVI events the pipeline sends along.
import { PipecatClient, SmallWebRTCTransport } from "./vendor/pipecat-client.js";

const $ = (id) => document.getElementById(id);

const params = new URLSearchParams(location.search);
const theme = params.get("theme");
if (theme === "light" || theme === "dark") document.documentElement.dataset.theme = theme;

// How the candidate answers: by speaking, or by typing (?input=text, set by
// the bot when it runs with --input text). The CSS shows the controls of the
// one and hides those of the other (.voice-only, .text-only).
const typed = params.get("input") === "text";
document.documentElement.dataset.input = typed ? "text" : "voice";
$("input-mode").textContent = typed ? "text" : "voice";

// The client of the current call. One client serves call after call, except
// after a cancelled connect, which leaves it in no state to trust: then a
// fresh one takes its place (see the Connect button). `wire` attaches this
// page's handlers; it is at the end of the file, after what they use.
let client = null;

function newClient() {
  const made = new PipecatClient({
    transport: new SmallWebRTCTransport(),
    enableMic: !typed,
    enableCam: false,
  });
  wire(made);
  return made;
}

// ---- connect / disconnect ----
//
// The transport says "connected" only once its whole handshake is through,
// and that includes the request that trickles the ICE candidates to the bot.
// The call itself is usually up before: the bot resolves the browser's mDNS
// candidates (Chrome sends those when the page holds no media permission, as
// when the candidate types) one by one with a timeout each, so that request
// can take seconds, and the interviewer's first words arrive while the client
// still reads "connecting". Hence the conversation is cleared when a call is
// started here, not when the transport says "connected" (that wiped the first
// sentences), and a connect that hangs can be cancelled instead of leaving a
// greyed-out button.

const connectButton = $("connect");
const BUSY = new Set(["initializing", "initialized", "authenticating", "authenticated", "connecting"]);
const LIVE = new Set(["connected", "ready"]);

function showState(element, state) {
  element.textContent = state;
  element.classList.toggle("live", LIVE.has(state));
  element.classList.toggle("failed", state === "error");
}

function showError(text) {
  $("error").textContent = text || "";
  $("error").hidden = !text;
}

function reason(error) {
  return (error && (error.message || error.error || error.data?.error || error.data?.message)) || String(error);
}

function showClientState(state) {
  showState($("client-state"), state);
  const live = LIVE.has(state);
  const busy = BUSY.has(state);
  connectButton.textContent = live ? "Disconnect" : busy ? "Cancel" : state === "disconnecting" ? "Disconnecting…" : "Connect";
  connectButton.disabled = state === "disconnecting";
  connectButton.classList.toggle("connected", live || busy);
  allowTyping(state === "ready");
}

function showCallEnded() {
  showState($("agent-state"), "disconnected");
  $("bot-bars").classList.remove("live");
  botLevel = stopLevel(botLevel);
  micLevel = stopLevel(micLevel);
}

connectButton.addEventListener("click", async () => {
  if (client.connected) {
    await client.disconnect();
    return;
  }
  if (BUSY.has(client.state)) {
    // Cancel. The handshake under way cannot be called off cleanly: its
    // pending steps go on in the client and can report "ready" later, for a
    // call that does not exist. So this client is dropped, handlers and all,
    // and once it has let go of the devices a fresh one takes its place; the
    // pending steps run out on the old one. (The media manager cannot be
    // handed over: it keeps the callbacks of the client that first set it up.)
    const old = client;
    connectButton.disabled = true;
    old.removeAllListeners();
    await old.disconnect().catch(() => {});
    client = newClient();
    showClientState("disconnected");
    showCallEnded();
    return;
  }
  const mine = client; // replaced if the candidate cancels meanwhile
  showError("");
  clearConversation();
  startMeters();
  try {
    // In two steps rather than startBotAndConnect, so that a Cancel during
    // the first (the request that starts the bot) is honoured.
    const started = await mine.startBot({
      endpoint: new URL("/start", location.origin).toString(),
      requestData: { transport: "webrtc" },
    });
    if (mine !== client) {
      mine.disconnect().catch(() => {}); // settles the dropped client
      return;
    }
    await mine.connect(started);
  } catch (error) {
    if (mine === client) showError(`Could not connect: ${reason(error)}`);
  }
});

// ---- bot audio, bot video ----

const botAudio = $("bot-audio");
const botVideo = $("bot-video");

function onTrackStarted(track, participant) {
  if (participant?.local) {
    if (track.kind === "audio") micLevel = level(track, micLevel);
    return;
  }
  if (track.kind === "audio") {
    botAudio.srcObject = new MediaStream([track]);
    botAudio.play().catch(() => {});
    botLevel = level(track, botLevel);
  } else if (track.kind === "video") {
    botVideo.srcObject = new MediaStream([track]);
    botVideo.hidden = false;
    $("bot-video-empty").hidden = true;
  }
}

function onTrackStopped(track, participant) {
  if (participant?.local || track.kind !== "video") return;
  botVideo.srcObject = null;
  botVideo.hidden = true;
  $("bot-video-empty").hidden = false;
}

$("speaker-mute").addEventListener("click", (event) => {
  botAudio.muted = !botAudio.muted;
  event.currentTarget.setAttribute("aria-pressed", String(botAudio.muted));
});

// ---- levels: the bars of the bot's voice, the meter of the microphone ----

let audioContext = null;
let botLevel = null;
let micLevel = null;
const bars = [...$("bot-bars").children];

function level(track, previous) {
  stopLevel(previous);
  if (!audioContext) return null;
  const source = audioContext.createMediaStreamSource(new MediaStream([track]));
  const analyser = audioContext.createAnalyser();
  analyser.fftSize = 64;
  analyser.smoothingTimeConstant = 0.7;
  source.connect(analyser);
  return { source, analyser, bins: new Uint8Array(analyser.frequencyBinCount) };
}

function stopLevel(current) {
  current?.source.disconnect();
  return null;
}

// Started by the Connect click: a browser lets audio run only after a gesture.
function startMeters() {
  if (audioContext) {
    audioContext.resume();
    return;
  }
  const AudioContextClass = window.AudioContext || window.webkitAudioContext;
  if (!AudioContextClass) return;
  audioContext = new AudioContextClass();
  const draw = () => {
    const room = $("bot-bars").clientHeight - 8;
    if (botLevel) botLevel.analyser.getByteFrequencyData(botLevel.bins);
    bars.forEach((bar, i) => {
      const value = botLevel ? botLevel.bins[i + 1] / 255 : 0;
      bar.style.height = `${8 + Math.round(value * Math.max(room, 0))}px`;
    });
    let peak = 0;
    if (micLevel && client.isMicEnabled) {
      micLevel.analyser.getByteFrequencyData(micLevel.bins);
      peak = Math.max(...micLevel.bins) / 255;
    }
    $("mic-level").style.width = `${Math.round(peak * 100)}%`;
    requestAnimationFrame(draw);
  };
  requestAnimationFrame(draw);
}

// ---- devices ----

function fill(select, devices, selectedId) {
  select.replaceChildren(
    ...devices.map((device, i) => {
      const option = document.createElement("option");
      option.value = device.deviceId;
      option.textContent = device.label || `${select.id} ${i + 1}`;
      return option;
    }),
  );
  if (!devices.length) select.append(new Option("default", ""));
  if (selectedId) select.value = selectedId;
}

$("mic").addEventListener("change", (event) => {
  if (event.target.value) client.updateMic(event.target.value);
});
$("speaker").addEventListener("change", (event) => {
  const id = event.target.value;
  if (!id) return;
  client.updateSpeaker(id);
  // The voice plays through this page's own <audio> element.
  botAudio.setSinkId?.(id).catch((error) => showError(`Speaker: ${reason(error)}`));
});
$("mic-mute").addEventListener("click", (event) => {
  const muted = client.isMicEnabled;
  client.enableMic(!muted);
  event.currentTarget.setAttribute("aria-pressed", String(muted));
});

// ---- conversation ----

const log = $("log");

// How the interviewer's text is shown (kept per browser): every segment holds
// its spoken and its unspoken part, the mode only decides how they look.
const MODES = ["karaoke", "captions", "instant"];
const renderMode = $("render-mode");
function setMode(mode) {
  if (!MODES.includes(mode)) mode = "karaoke";
  renderMode.value = mode;
  log.classList.remove(...MODES);
  log.classList.add(mode);
  try { localStorage.setItem("interviewer.renderMode", mode); } catch (error) {}
}
try { setMode(localStorage.getItem("interviewer.renderMode")); } catch (error) { setMode("karaoke"); }
renderMode.addEventListener("change", (event) => setMode(event.target.value));
const segments = new Map(); // bot-output segment id -> { turn, segment }
let turns = [];
let unnumbered = 0;

function newTurn(role) {
  const element = document.createElement("div");
  element.className = `turn ${role}`;
  const who = document.createElement("div");
  who.className = "who";
  const time = document.createElement("time");
  time.textContent = new Date().toLocaleTimeString("en-GB");
  who.append(role, time);
  const text = document.createElement("p");
  text.className = "text";
  element.append(who, text);
  $("log-empty").hidden = true;
  log.append(element);
  const turn = { role, element, who, text, final: false, parts: [] };
  turns.push(turn);
  return turn;
}

function lastTurn(role) {
  const turn = turns[turns.length - 1];
  return turn && turn.role === role ? turn : null;
}

function follow(update) {
  const atEnd = log.scrollHeight - log.scrollTop - log.clientHeight < 40;
  update();
  if (atEnd) log.scrollTop = log.scrollHeight;
}

// A new call starts with an empty conversation: called when Connect is
// pressed (see there for why not when the transport reports "connected").
function clearConversation() {
  turns.forEach((turn) => turn.element.remove());
  turns = [];
  segments.clear();
  unnumbered = 0;
  $("log-empty").hidden = false;
  $("log-empty").textContent = "Waiting for the interviewer…";
}

// What the candidate said, as the pipeline transcribed it — or typed: the
// pipeline reports a sent text back the same way ("chat"), each as a turn of
// its own.
function onUserInput(data) {
  if (!data?.text || data.input_type === "backchannel") return;
  follow(() => {
    let turn = data.input_type === "chat" ? null : lastTurn("candidate");
    if (!turn) turn = newTurn("candidate");
    if (data.final) {
      turn.parts.push(data.text.trim());
      turn.text.textContent = turn.parts.join(" ");
    } else {
      turn.text.textContent = [...turn.parts, data.text.trim()].join(" ");
    }
    turn.element.classList.toggle("interim", !data.final);
  });
}

// The interviewer's reply, segment by segment (its sentences). A segment is
// announced before it is spoken and reported again as the voice gets through
// it: the render mode decides how its unspoken part is shown.
function onBotOutput(data) {
  const type = data?.output_type;
  if (!data?.text || type === "word" || type === "token" || type === "backchannel"
      || type === "expression_sound" || type === "expression_pause") return;
  follow(() => {
    const id = data.segment_id ?? `n${unnumbered++}`;
    let entry = segments.get(id);
    if (!entry) {
      const turn = lastTurn("interviewer") || newTurn("interviewer");
      const spoken = document.createElement("span");
      const unspoken = document.createElement("span");
      unspoken.className = "unspoken";
      turn.text.append(spoken, unspoken, " ");
      entry = { turn, spoken, unspoken };
      segments.set(id, entry);
    }
    const progress = data.spoken_progress;
    if (data.will_be_spoken === false) {
      entry.spoken.textContent = data.text;
      entry.unspoken.textContent = "";
    } else if (progress) {
      entry.spoken.textContent = progress.accumulated_text || "";
      entry.unspoken.textContent = progress.remaining_text || "";
    } else if (data.spoken_status === "new") {
      entry.unspoken.textContent = data.text;
    } else {
      entry.spoken.textContent = data.text;
      entry.unspoken.textContent = "";
    }
  });
}

function onBotInterrupted() {
  const turn = lastTurn("interviewer");
  if (!turn || turn.who.querySelector(".tag")) return;
  const tag = document.createElement("span");
  tag.className = "tag";
  tag.textContent = "interrupted";
  turn.who.append(tag);
}

// ---- typing: the candidate's answer as text (?input=text) ----

const composer = $("composer");
const compose = $("compose");
const sendButton = $("send");

function allowTyping(ready) {
  compose.disabled = !ready;
  sendButton.disabled = !ready;
}

// Sent over the call's data channel. The pipeline appends the text to the
// conversation context as the candidate's turn and runs the interviewer; sent
// while the interviewer talks, it interrupts it, as speaking does. The text
// shows up in the log when the pipeline reports it back (userInput above).
composer.addEventListener("submit", async (event) => {
  event.preventDefault();
  const text = compose.value.trim();
  if (!text || compose.disabled) return;
  showError("");
  try {
    await client.sendText(text, { run_immediately: true });
    compose.value = "";
    compose.focus();
  } catch (error) {
    showError(`Could not send: ${reason(error)}`);
  }
});

compose.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey && !event.isComposing) {
    event.preventDefault();
    composer.requestSubmit();
  }
});

// ---- the client's events ----

function wire(made) {
  made.on("transportStateChanged", showClientState);
  made.on("botStarted", (response) => {
    $("session-id").textContent = response?.sessionId || "–";
    $("session-id").title = response?.sessionId || "";
  });
  made.on("botConnected", () => showState($("agent-state"), "connected"));
  made.on("botReady", (data) => {
    showState($("agent-state"), "ready");
    $("rtvi-server").textContent = data?.version || "–";
  });
  made.on("botDisconnected", () => showState($("agent-state"), "disconnected"));
  made.on("disconnected", showCallEnded);
  made.on("error", (message) => showError(reason(message)));
  made.on("deviceError", (error) => showError(`Device: ${reason(error)}`));

  made.on("trackStarted", onTrackStarted);
  made.on("trackStopped", onTrackStopped);
  made.on("botStartedSpeaking", () => $("bot-bars").classList.add("live"));
  made.on("botStoppedSpeaking", () => $("bot-bars").classList.remove("live"));

  made.on("availableMicsUpdated", (mics) => fill($("mic"), mics, made.selectedMic?.deviceId));
  made.on("availableSpeakersUpdated", (speakers) => fill($("speaker"), speakers, made.selectedSpeaker?.deviceId));
  made.on("micUpdated", (mic) => { if (mic?.deviceId) $("mic").value = mic.deviceId; });
  made.on("speakerUpdated", (speaker) => { if (speaker?.deviceId) $("speaker").value = speaker.deviceId; });

  made.on("userInput", onUserInput);
  made.on("botOutput", onBotOutput);
  made.on("botInterrupted", onBotInterrupted);
}

client = newClient();
$("rtvi-client").textContent = client.version;
