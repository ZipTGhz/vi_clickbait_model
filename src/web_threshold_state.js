/* Browser-session threshold profiles. Model selection and inference read the same profiles. */
globalThis.clickbaitWebThresholds = (() => {
  const profiles = new Map();
  const statuses = new Map();
  let selected, modelCatalog;

  function profile(catalog, model) {
    const entry = catalog?.[model];
    return profiles.get(model) ?? {custom:false,full:entry?.full ?? 40,masked:entry?.masked ?? 53};
  }

  function metadata(catalog, model) {
    const entry = catalog[model];
    if (!entry) return "";
    const template = document.createElement("template");
    template.innerHTML = entry.html[statuses.get(model)] ?? entry.html.initial;
    const current = profile(catalog,model);
    if (current.custom) {
      const [full,masked] = template.content.querySelectorAll(".acb-thresh-val");
      for (const [node,value] of [[full,current.full],[masked,current.masked]]) {
        node.classList.add("is-custom");
        node.textContent = "Tùy chỉnh: " + value + "%";
      }
    }
    return template.innerHTML;
  }

  async function refreshStatus(catalog, model) {
    const entry = catalog[model];
    if (!entry || entry.status !== "not_loaded" || statuses.get(model) === "loaded") return;
    try {
      const response = await fetch("/api/health",{signal:AbortSignal.timeout(4_000)});
      if (!response.ok) return;
      const status = (await response.json()).models?.find(row => row.id === entry.id)?.status;
      if (status !== "loaded") return;
      statuses.set(model,status);
      // A status reply can update the card only while it still represents this model.
      const card = document.querySelector("#article-model-meta .acb-model-meta");
      if (selected !== model || card?.dataset.modelId !== entry.id) return;
      const template = document.createElement("template");
      template.innerHTML = metadata(catalog,model);
      card.replaceWith(template.content.firstElementChild);
    } catch {
      // Keep the last catalog status while the backend is unreachable.
    }
  }

  function update(catalog, model, action, value) {
    modelCatalog = catalog;
    const previous = selected;
    selected = model;
    switch (action) {
      case "mode":
        if (!value) profiles.delete(model);
        else if (!profiles.has(model)) profiles.set(model,{...profile(catalog,model),custom:true});
        break;
      case "reset":
        profiles.delete(model);
        break;
      case "full":
      case "masked": {
        const current = profile(catalog,model);
        // Slider events captured from the previous selection cannot edit the new model.
        if (previous === model && current.custom && Number.isInteger(value) && value >= 20 && value <= 90) {
          profiles.set(model,{...current,[action]:value});
        }
        return [undefined,undefined,undefined,metadata(catalog,model)];
      }
    }
    if (previous !== model) void refreshStatus(catalog,model);
    const {custom,full,masked} = profile(catalog,model);
    return [custom,{__type__:"update",value:full,interactive:custom},
      {__type__:"update",value:masked,interactive:custom},metadata(catalog,model)];
  }

  function inputs(model, fallbackFull, fallbackMasked) {
    const current = profiles.get(model) ?? modelCatalog?.[model];
    return current
      ? [Boolean(current.custom),current.full,current.masked]
      : [false,fallbackFull,fallbackMasked];
  }

  function drafts() {
    return Object.fromEntries(Array.from(profiles,([model,value]) =>
      [model,[value.custom,value.full,value.masked]]));
  }

  return {init(catalog) { modelCatalog = catalog; },update,inputs,drafts};
})();
