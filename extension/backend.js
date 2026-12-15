/* MV3 worker API broker. All fetch targets are the configured loopback origin. */
(() => {
  "use strict";
  const C = globalThis.ClickbaitContract;
  const CAPACITY = 512;
  const TTL = 120_000;
  const BATCH_MAX = 100;

  class BackendError extends Error {
    constructor(code, detail) {
      super(detail || C.MESSAGES[code]);
      this.code = code;
    }
  }

  function requireContract(condition, code = "invalid_response") {
    if (!condition) throw new BackendError(code);
  }

  function createBackendClient(fetcher = globalThis.fetch, now = () => Date.now()) {
    const cache = new Map();
    const healthRequests = new Map();
    const batches = new Map();
    const predictions = new Map();
    const sessions = new Map();

    async function request(settings, path, body, timeout = 4000) {
      let response;
      try {
        response = await fetcher(settings.apiUrl + path, {
          method: body === undefined ? "GET" : "POST",
          ...(body === undefined ? {} : {
            headers: { "Content-Type": "application/json" }, body: JSON.stringify(body)
          }),
          credentials: "omit", cache: "no-store", redirect: "error", signal: AbortSignal.timeout(timeout)
        });
      } catch (error) {
        throw new BackendError(["TimeoutError", "AbortError"].includes(error?.name) ? "timeout" : "connection");
      }
      if (!response.ok) {
        if (response.status === 503) {
          const error = await response.json().catch(() => null);
          throw new BackendError("model_unavailable", typeof error?.unavailable_reason === "string"
            ? error.unavailable_reason.slice(0,500) : undefined);
        }
        throw new BackendError([400,422].includes(response.status) ? "invalid_input" : "backend_error");
      }
      try {
        return await response.json();
      } catch (error) {
        throw new BackendError(["TimeoutError", "AbortError"].includes(error?.name) ? "timeout" : "invalid_response");
      }
    }

    function forgetSession(settings) {
      sessions.delete(settings.apiUrl);
      cache.clear();
    }

    async function health(settings) {
      if (healthRequests.has(settings.apiUrl)) return healthRequests.get(settings.apiUrl);
      const pending = request(settings, "/api/health", undefined, 2200).then(data => {
        requireContract(C.validHealth(data));
        const key = C.identity(data,{apiUrl:settings.apiUrl,thresholdMode:"model"});
        const previous = sessions.get(settings.apiUrl);
        if (previous && previous.key !== key) forgetSession(settings);
        const current = {model:data,key,checkedAt:now(),epoch:previous?.key === key ? previous.epoch : crypto.randomUUID()};
        sessions.set(settings.apiUrl,current);
        return current;
      }).catch(error => {
        forgetSession(settings);
        throw error;
      }).finally(() => healthRequests.delete(settings.apiUrl));
      healthRequests.set(settings.apiUrl, pending);
      return pending;
    }

    function activeSession(initial,settings) {
      const current = sessions.get(settings.apiUrl);
      requireContract(current?.epoch === initial.epoch,"backend_changed");
      requireContract(C.identity(initial.model,settings) === C.identity(current.model,settings),"backend_changed");
      return current;
    }

    async function attest(initial,settings) {
      let current = activeSession(initial,settings);
      if (now()-current.checkedAt >= C.HEALTH_POLL_MS) {
        await health(settings);
        current = activeSession(initial,settings);
      }
      return {protocol:C.SESSION_PROTOCOL,model:current.model,epoch:current.epoch,checkedAt:current.checkedAt,
        policyKey:C.policyKey(settings)};
    }

    function failPrediction(error,initial,settings) {
      if (error.code === "backend_changed" && sessions.get(settings.apiUrl)?.epoch === initial.epoch) forgetSession(settings);
      throw error;
    }

    function available(health,settings) {
      const model = C.selectedModel(health,settings);
      if (!model || model.status === "unavailable") throw new BackendError("model_unavailable",model?.unavailable_reason);
    }

    function resultFor(result, model, settings) {
      requireContract(C.validResult(result, model, settings));
      return result;
    }

    function sameInstance(data, model) {
      requireContract(data?.backend_instance === model.backend_instance, "backend_changed");
    }

    function getCached(key,model,settings) {
      const entry = cache.get(key);
      if (!entry) return;
      cache.delete(key);
      if (now() - entry.timestamp >= TTL || !C.validResult(entry.value,model,settings)) return;
      cache.set(key, entry);
      return entry.value;
    }

    function remember(key, value) {
      cache.delete(key);
      cache.set(key, { value, timestamp: now() });
      while (cache.size > CAPACITY) cache.delete(cache.keys().next().value);
    }

    function article(title, lead = "") {
      requireContract(typeof title === "string" && title.trim() && title.length <= 500
        && (lead === null || typeof lead === "string" && lead.length <= 2500), "invalid_input");
      return { title, lead_paragraph: lead ?? "" };
    }

    async function batch(raw, settings) {
      requireContract(Array.isArray(raw) && raw.length > 0 && raw.length <= 500, "invalid_input");
      const ids = new Set();
      const input = raw.map(item => {
        const id = item?.id;
        requireContract(typeof id === "string" && id.trim() && id.length <= 128 && !ids.has(id), "invalid_input");
        ids.add(id);
        return { id, ...article(item.title, item.lead_paragraph) };
      });
      const initial = await health(settings);
      try {
        return await predictBatch(input,settings,initial);
      } catch (error) {
        failPrediction(error,initial,settings);
      }
    }

    async function predictBatch(input,settings,initial) {
      const model = initial.model;
      available(model,settings);
      const scope = JSON.stringify([initial.epoch,C.identity(model,settings)]);
      const keyed = new Map(), answers = new Map();
      const keys = input.map(item => {
        const key = JSON.stringify([scope,item.title,item.lead_paragraph]);
        keyed.set(key, item);
        return key;
      });
      const missing = [];
      for (const [key,item] of keyed) {
        const result = getCached(key,model,settings);
        if (result) answers.set(key,result);
        else missing.push([key,item]);
      }

      let batchRequests = 0;
      let batchMs = 0;
      for (let start = 0; start < missing.length; start += BATCH_MAX) {
        const part = missing.slice(start,start + BATCH_MAX).filter(([key]) => {
          const cached = getCached(key,model,settings);
          if (cached) answers.set(key,cached);
          return !cached;
        });
        const fresh = part.filter(([key]) => !batches.has(key));
        if (fresh.length) {
          batchRequests++;
          const items = fresh.map(([,item],i) => ({ ...item, id: String(i) }));
          const pending = request(settings,"/api/predict_batch",{items,...C.requestBody(settings,model)},C.predictionTimeout(settings))
            .then(data => {
              sameInstance(data,model);
              requireContract(Array.isArray(data.results) && data.count === items.length && data.results.length === items.length);
              const result = new Map();
              for (const row of data.results) {
                const index = Number(row?.id);
                requireContract(Number.isInteger(index) && items[index]?.id === row?.id && !result.has(index));
                result.set(index,resultFor(row,model,settings));
              }
              return result;
            });
          fresh.forEach(([key],i) => {
            batches.set(key,pending.then(result => {
              activeSession(initial,settings);
              const row = result.get(i);
              remember(key,row);
              return row;
            }).finally(() => batches.delete(key)));
          });
        }
        const before = performance.now();
        await Promise.all(part.map(async ([key]) => answers.set(key,await batches.get(key))));
        activeSession(initial,settings);
        batchMs += performance.now()-before;
      }
      const session = await attest(initial,settings);
      return {
        results: input.map((item,i) => ({ ...answers.get(keys[i]),id:item.id })),
        engine: C.engine(settings), backendInstance: model.backend_instance, session,
        metrics: { uniqueInputs:keyed.size,cacheHits:keyed.size-missing.length,
          cacheMisses:missing.length,batchRequests,batchMs }
      };
    }

    async function predict(path, body, settings) {
      const initial = await health(settings);
      try {
        available(initial.model,settings);
        const key = JSON.stringify([initial.epoch,C.identity(initial.model,settings),path,body]);
        if (!predictions.has(key)) {
          const timeout = path.endsWith("analyze_url") ? Math.max(10_000,C.predictionTimeout(settings)) : C.predictionTimeout(settings);
          const pending = request(settings,path,{...body,...C.requestBody(settings,initial.model)},timeout)
            .finally(() => predictions.delete(key));
          predictions.set(key,pending);
        }
        const result = await predictions.get(key);
        sameInstance(result,initial.model);
        resultFor(result,initial.model,settings);
        return {...result,session:await attest(initial,settings)};
      } catch (error) {
        failPrediction(error,initial,settings);
      }
    }

    return {
      health:async settings => attest(await health(settings),settings),
      isCurrent:(session,settings) => C.validSession(session,settings,now())
        && sessions.get(settings.apiUrl)?.epoch === session.epoch
        && C.identity(sessions.get(settings.apiUrl).model,settings) === C.identity(session.model,settings),
      batch,
      single: (title,lead,settings) => predict("/api/predict",article(title,lead),settings),
      analyze: (url,settings) => {
        requireContract(C.allowedNewsURL(url),"unsupported_url");
        return predict("/api/analyze_url",{url},settings);
      },
      feedback: (payload,settings) => request(settings,"/api/feedback",payload)
    };
  }

  globalThis.ClickbaitBackend = Object.freeze({ createBackendClient, BackendError, BATCH_MAX });
})();
