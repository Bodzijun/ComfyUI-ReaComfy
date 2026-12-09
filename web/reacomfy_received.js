// ReaComfy: show the text a REAPER input node received.
//
// REAPER Text Input and REAPER MIDI -> YuE2 Score read their text from the
// REAPER request when the workflow runs, so it is not a widget value. The node
// keeps it in its properties ("ReaComfy received"), and ComfyUI saves those
// with the workflow inside every result (PNG, FLAC). This shows it on the node
// after a run and again when such a file is dropped back on ComfyUI.
import { app } from "../../scripts/app.js";
import { ComfyWidgets } from "../../scripts/widgets.js";

const PROPERTY = "ReaComfy received";
const WIDGET = "received from REAPER";
const NODES = new Set(["REAPERTextInput", "REAPERMidiToScore"]);

function show(node, text) {
  if (typeof text !== "string") return;
  node.properties = node.properties || {};
  node.properties[PROPERTY] = text;
  let widget = node.widgets?.find((w) => w.name === WIDGET);
  if (!widget) {
    widget = ComfyWidgets.STRING(node, WIDGET, ["STRING", { multiline: true }], app).widget;
    widget.serialize = false; // not an input: the property carries it
    widget.options = { ...(widget.options || {}), serialize: false }; // not sent to the server either
    if (widget.inputEl) {
      widget.inputEl.readOnly = true;
      widget.inputEl.style.opacity = 0.75;
    }
  }
  widget.value = text;
  if (widget.inputEl) widget.inputEl.value = text;
  node.setDirtyCanvas?.(true, true);
}

app.registerExtension({
  name: "ReaComfy.ReceivedText",
  async beforeRegisterNodeDef(nodeType, nodeData) {
    if (!NODES.has(nodeData.name)) return;
    const onExecuted = nodeType.prototype.onExecuted;
    nodeType.prototype.onExecuted = function (message) {
      onExecuted?.apply(this, arguments);
      const text = message?.text;
      if (Array.isArray(text)) show(this, text.join(""));
    };
    const onConfigure = nodeType.prototype.onConfigure;
    nodeType.prototype.onConfigure = function (info) {
      onConfigure?.apply(this, arguments);
      const text = info?.properties?.[PROPERTY];
      if (text !== undefined) show(this, text);
    };
  },
});
