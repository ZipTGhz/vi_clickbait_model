/* Supported headline and sapo structures. Text is read from the live DOM. */
(() => {
  "use strict";

  const CARD = "[data-acb-article],article,.item-news,.box-category-item,.knswli,.news-item,.story,.news-card,.item-news-common";
  const HEADLINE = "[data-acb-title],h1 a,h2 a,h3 a,h4 a,.title-news a,.article-title a,.story__heading a,.knswli-title a,a.title,a.tit,a.post-title,a.article-title,.title a,.tit a";
  const SAPO = "[data-acb-sapo],.description,.sapo,.summary,.article-excerpt,.knswli-sapo,.story__summary";
  const DETAIL = "[data-acb-detail-title],h1.title-detail,h1.article-title,h1.the-article-title,h1.kbwc-title,h1.detail-title,main article h1";
  const DETAIL_SAPO = "[data-acb-detail-sapo],p.description,h2.sapo,div.sapo,h2.detail-sapo,.singular-sapo,.article-sapo,.summary,.cms-desc";
  const EXCLUDE = "[data-vn-acb-owned],[hidden],[aria-hidden='true'],nav,footer,[role='navigation'],[role='tab'],[data-ad],[data-ad-slot],.advertisement,.ads,.sponsored,.banner-ad,[rel~='sponsored'],.count_cmt,.meta-news";
  const TITLE_WIDGET = ".box-category-comment,.count_cmt,[data-vn-acb-owned],[aria-hidden='true']";
  const PUBLISHERS = {
    "kenh14.vn": {
      link: /\/[^/]+-\d{12,}\.chn$/i,
      headline: "a.knswli-relate",
      card: ".knswli-relate-wrap,.koli,.klwfnswn,.klwfn-left,.klwfn-right,.ep-news-big,.ep-news-small-li",
      sapo: ".klwfnl-sapo,.klwfnr-sapo,.klwfnswn-sapo"
    },
    "vnexpress.net": {
      link: /\/[^/]+-\d{6,}\.html$/i,
      headline: ".title_news a",
      card: ".list-sub-feature > li",
      sapo: ".extend-lead"
    },
    "tuoitre.vn": {
      link: /\/[^/]+-\d{12,}\.htm$/i,
      headline: "a.box-category-link-title,.box-author-item a.link-title",
      card: ".box-author-item",
      sapo: ".box-category-sapo,.box-category-des,.des"
    }
  };

  const normalize = (text) => String(text ?? "").replace(/\s+/gu," ").replace(/[\u200b\ufeff]/gu,"").trim();
  const excluded = (el) => !el || Boolean(el.closest(EXCLUDE));
  const titleValid = (title) => title.length > 0 && title.length <= 500;
  const leadText = (node) => normalize(node?.textContent).slice(0,2500);

  function publisherFor(hostname) {
    return Object.keys(PUBLISHERS).find(host => hostname === host || hostname === "www."+host);
  }

  function articleURL(link,location,explicit) {
    try {
      if (!link?.getAttribute("href")) return "";
      const raw = link.getAttribute("href");
      const url = new URL(raw,location.href);
      const demo = explicit && ((location.protocol === "file:" && location.pathname.endsWith("/demo_news.html"))
        || (["127.0.0.1","localhost"].includes(location.hostname) && location.pathname === "/demo-news"));
      if (demo && raw.startsWith("#") && raw.length > 1) return url.href;
      if (!globalThis.ClickbaitContract.allowedNewsURL(url.href) || raw.startsWith("#")
          || /^#(?:box_comments?|comments?|binh-luan)(?:[_-]|$)/i.test(url.hash)
          || url.pathname === "/" || url.pathname === location.pathname && url.hostname === location.hostname
          || url.username || url.password) return "";
      url.hash = "";
      for (const key of Array.from(url.searchParams.keys())) {
        if (/^utm_|^(fbclid|gclid)$/i.test(key)) url.searchParams.delete(key);
      }
      return url.href;
    } catch (_) { return ""; }
  }

  function titleTextNodes(link) {
    const walker = link.ownerDocument.createTreeWalker(link,NodeFilter.SHOW_TEXT);
    const nodes = [];
    while (walker.nextNode()) {
      const node = walker.currentNode;
      if (!node.parentElement.closest(TITLE_WIDGET)) nodes.push(node);
    }
    return nodes;
  }

  function headlineText(link) {
    const text = link.querySelector(TITLE_WIDGET)
      ? titleTextNodes(link).map(node => node.data).join("") : link.textContent;
    return normalize(text) || normalize(link.getAttribute("title")) || normalize(link.getAttribute("aria-label"));
  }

  function detailArticle(doc,location,originalTitle) {
    const metaType = doc.querySelector("meta[property='og:type']")?.content;
    const el = doc.querySelector(DETAIL) || (metaType === "article" ? doc.querySelector("main h1, h1") : null);
    if (excluded(el) || el.querySelector("a") && !el.hasAttribute("data-acb-detail-title")) return null;
    const title = originalTitle(el) ?? normalize(el.textContent);
    if (!titleValid(title)) return null;
    const root = el.closest("article,main,[data-acb-detail],.detail") || doc;
    const localLead = root.querySelector(DETAIL_SAPO);
    const meta = metaType === "article" ? doc.querySelector("meta[property='og:description']") : null;
    const lead = excluded(localLead) ? normalize(meta?.content).slice(0,2500) : leadText(localLead);
    return { kind:"detail",title,lead,url:location.href,titleEl:el };
  }

  function collect(doc,location,originalTitle = () => undefined) {
    const output = [];
    const seenLinks = new Set(), seenURLs = new Set(), leads = new Map();
    const host = publisherFor(location.hostname);
    const publisher = PUBLISHERS[host];
    const headlines = publisher ? HEADLINE+","+publisher.headline : HEADLINE;
    const cards = publisher ? CARD+","+publisher.card : CARD;
    const sapos = publisher ? SAPO+","+publisher.sapo : SAPO;
    const detail = detailArticle(doc,location,originalTitle);
    if (detail) output.push(detail);
    for (const candidate of doc.querySelectorAll(headlines)) {
      if (excluded(candidate)) continue;
      const link = candidate.matches("a") ? candidate : candidate.querySelector("a");
      if (excluded(link) || seenLinks.has(link) || link.closest(".hidden")) continue;
      const card = link.closest(cards);
      const explicit = Boolean(card?.hasAttribute("data-acb-article"));
      const url = articleURL(link,location,explicit);
      if (!url) continue;
      if (publisher && !explicit) {
        const destination = new URL(url);
        if (publisherFor(destination.hostname) !== host || !publisher.link.test(destination.pathname)
            || destination.pathname.startsWith("/video/") || destination.pathname.startsWith("/tac-gia/")) continue;
      } else if (!card || link.closest("aside") || seenURLs.has(url)) continue;
      const title = originalTitle(link) ?? headlineText(link);
      if (!titleValid(title)) continue;
      const description = card && Array.from(card.querySelectorAll(sapos)).find(node => {
        if (excluded(node) || node.closest(".hidden") || node.contains(link) || node.closest(cards) !== card) return false;
        const sapoLink = node.matches("a[href]") ? node : node.querySelector("a[href]");
        return !sapoLink || articleURL(sapoLink,location,explicit) === url;
      });
      const lead = normalize(card?.getAttribute("data-acb-sapo")).slice(0,2500) || leadText(description);
      const leadKey = JSON.stringify([url,title]);
      if (lead && !leads.has(leadKey)) leads.set(leadKey,lead);
      seenLinks.add(link);
      seenURLs.add(url);
      const heading = publisher && link.closest("h1,h2,h3,h4");
      const placement = heading && !heading.closest(".klwfn-left") ? heading : link;
      output.push({kind:"listing",title,lead,url,titleEl:link,placement});
      if (output.length >= 500) break;
    }
    for (const item of output) {
      if (!item.lead) item.lead = leads.get(JSON.stringify([item.url,item.title])) || "";
    }
    return output;
  }

  globalThis.ClickbaitArticles = Object.freeze({ collect, normalize, articleURL, titleTextNodes });
})();
