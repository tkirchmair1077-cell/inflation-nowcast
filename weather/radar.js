/* Lazy 48 h forecast map. Draws Alps or Europe ICON grids on a Leaflet basemap. */
(function(){
  "use strict";

  var LEAFLET_CSS = "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.css";
  var LEAFLET_JS = "https://cdn.jsdelivr.net/npm/leaflet@1.9.4/dist/leaflet.js";
  var LEAFLET_CSS_SRI = "sha256-p4NxAoJBhIIN+hmNHrzRCf9tD/miZyoHS5obTRR9BMY=";
  var LEAFLET_JS_SRI = "sha256-20nQCchB9co0qIjJZRGuk2/Z9VM+kNiyxNV1lvTlZBo=";
  var PLAY_MS = 700;
  var VIEWS = {
    alps: { lat: 47.05, lon: 9.4, zoom: 6, domain: "alps", label: "Alpen" },
    europe: { lat: 53, lon: 14.5, zoom: 4, domain: "europe", label: "Europa" },
    zurich: { lat: 47.376, lon: 8.541, zoom: 8, domain: "alps", label: "Zürich" },
    lech: { lat: 47.208, lon: 10.142, zoom: 8, domain: "alps", label: "Lech" }
  };

  var state = {
    started: false,
    loading: false,
    map: null,
    overlay: null,
    grid: null,
    grids: { alps: null, europe: null },
    domain: "alps",
    view: "alps",
    index: 0,
    playing: false,
    timer: null,
    showRain: true,
    showCloud: true
  };

  function $(id){ return document.getElementById(id); }

  function stamp(iso){
    var m = String(iso || "").match(/^(\d{4})-(\d{2})-(\d{2})T(\d{2}):(\d{2})/);
    if(!m) return "–";
    var wd = ["So", "Mo", "Di", "Mi", "Do", "Fr", "Sa"][new Date(Date.UTC(+m[1], +m[2] - 1, +m[3])).getUTCDay()];
    return wd + " " + m[3] + "." + m[2] + ". " + m[4] + ":" + m[5];
  }

  function runLabel(iso){
    if(!iso) return "Laufzeit n/v";
    var d = new Date(iso);
    if(isNaN(d.getTime())) return "Lauf " + iso;
    try{
      return "Lauf " + new Intl.DateTimeFormat("de-CH", {
        timeZone: "Europe/Zurich", day: "2-digit", month: "2-digit", hour: "2-digit", minute: "2-digit", hour12: false
      }).format(d).replace(",", "") + " Uhr";
    }catch(e){
      return "Lauf " + iso;
    }
  }

  function showFallback(msg){
    var fall = $("radarFall");
    if(!fall) return;
    fall.hidden = false;
    fall.textContent = msg || "Vorschaukarte derzeit nicht verfügbar. Bitte später erneut versuchen.";
  }

  function loadCss(){
    return new Promise(function(resolve, reject){
      if(document.querySelector("link[data-radar-leaflet]")){ resolve(); return; }
      var link = document.createElement("link");
      link.rel = "stylesheet";
      link.href = LEAFLET_CSS;
      link.integrity = LEAFLET_CSS_SRI;
      link.crossOrigin = "anonymous";
      link.setAttribute("data-radar-leaflet", "1");
      link.onload = function(){ resolve(); };
      link.onerror = function(){ reject(new Error("leaflet-css")); };
      document.head.appendChild(link);
    });
  }

  function loadScript(){
    return new Promise(function(resolve, reject){
      if(window.L){ resolve(); return; }
      var s = document.createElement("script");
      s.src = LEAFLET_JS;
      s.integrity = LEAFLET_JS_SRI;
      s.crossOrigin = "anonymous";
      s.onload = function(){ window.L ? resolve() : reject(new Error("leaflet-missing")); };
      s.onerror = function(){ reject(new Error("leaflet-js")); };
      document.head.appendChild(s);
    });
  }

  function cleanGrid(grid){
    if(!grid || !Array.isArray(grid.times) || !grid.times.length || !Array.isArray(grid.cloud)) throw new Error("empty");
    var keep = [];
    grid.times.forEach(function(t, i){
      var c = grid.cloud[i] || [];
      var p = (grid.precip_tenth_mm && grid.precip_tenth_mm[i]) || [];
      var ok = c.length && p.length && c.every(function(v){ return v !== null && v !== undefined; }) && p.every(function(v){ return v !== null && v !== undefined; });
      if(ok) keep.push(i);
    });
    if(!keep.length) throw new Error("empty");
    grid.times = keep.map(function(i){ return grid.times[i]; });
    grid.cloud = keep.map(function(i){ return grid.cloud[i]; });
    grid.precip_tenth_mm = keep.map(function(i){ return grid.precip_tenth_mm[i]; });
    if(grid.models) grid.models = keep.map(function(i){ return grid.models[i]; });
    if(grid.precip_hours) grid.precip_hours = keep.map(function(i){ return grid.precip_hours[i]; });
    return grid;
  }

  function fetchGrid(path){
    return fetch(path + "?v=" + Date.now(), { cache: "no-store" }).then(function(r){
      if(!r.ok) throw new Error("HTTP " + r.status);
      return r.json();
    }).then(cleanGrid);
  }

  function sample(field, lat, lon){
    var g = state.grid;
    var fy = (lat - g.lat0) / g.dlat;
    var fx = (lon - g.lon0) / g.dlon;
    if(fy < 0 || fx < 0 || fy > g.nlat - 1 || fx > g.nlon - 1) return null;
    var y0 = Math.floor(fy), x0 = Math.floor(fx);
    var y1 = Math.min(g.nlat - 1, y0 + 1), x1 = Math.min(g.nlon - 1, x0 + 1);
    var ty = fy - y0, tx = fx - x0;
    function at(y, x){
      var v = field[y * g.nlon + x];
      return (v === null || v === undefined) ? null : v;
    }
    var v00 = at(y0, x0), v10 = at(y0, x1), v01 = at(y1, x0), v11 = at(y1, x1);
    if(v00 === null || v10 === null || v01 === null || v11 === null) return v00;
    var a = v00 * (1 - tx) + v10 * tx;
    var b = v01 * (1 - tx) + v11 * tx;
    return a * (1 - ty) + b * ty;
  }

  function precipColor(mm){
    if(mm < 0.5) return [159, 212, 255, Math.min(0.75, 0.25 + mm)];
    if(mm < 2) return [47, 125, 225, 0.72];
    return [123, 44, 191, 0.8];
  }

  function drawFrame(i){
    var g = state.grid;
    var scale = state.domain === "europe" ? 10 : 6;
    var w = Math.max(2, (g.nlon - 1) * scale);
    var h = Math.max(2, (g.nlat - 1) * scale);
    var canvas = document.createElement("canvas");
    canvas.width = w;
    canvas.height = h;
    var ctx = canvas.getContext("2d");
    var img = ctx.createImageData(w, h);
    var cloud = g.cloud[i];
    var precip = g.precip_tenth_mm[i];
    for(var y = 0; y < h; y++){
      var lat = g.north - (y + 0.5) / h * (g.north - g.south);
      for(var x = 0; x < w; x++){
        var lon = g.west + (x + 0.5) / w * (g.east - g.west);
        var o = (y * w + x) * 4;
        var r = 0, gc = 0, b = 0, a = 0;
        if(state.showCloud){
          var cc = sample(cloud, lat, lon);
          if(cc !== null && cc > 12){
            // Bright cloud veil: light cover stays clear, dense cover is visible, map is not darkened.
            var ca = Math.min(0.74, (cc - 12) / 88 * 0.74);
            r = 255; gc = 255; b = 255; a = ca;
          }
        }
        if(state.showRain){
          var pt = sample(precip, lat, lon);
          if(pt !== null && pt >= 1){
            var col = precipColor(pt / 10);
            var pa = col[3];
            r = Math.round(r * (1 - pa) + col[0] * pa);
            gc = Math.round(gc * (1 - pa) + col[1] * pa);
            b = Math.round(b * (1 - pa) + col[2] * pa);
            a = Math.max(a, pa);
          }
        }
        img.data[o] = r;
        img.data[o + 1] = gc;
        img.data[o + 2] = b;
        img.data[o + 3] = Math.round(a * 255);
      }
    }
    ctx.putImageData(img, 0, 0);
    return canvas.toDataURL("image/png");
  }

  function gridCaption(g){
    if(!g) return "";
    var step = g.dlat;
    var stepLabel = (Math.abs(step - Math.round(step)) < 1e-9) ? String(Math.round(step)) : String(step).replace(".", ",");
    var model = g.model || "";
    if(g.model_id === "icon_seamless") model = "ICON seamless (ICON-D2, danach ICON-EU)";
    else if(g.model_id === "icon_eu") model = "ICON-EU";
    return "Modell " + model + " · " + runLabel(g.run) +
      " · 2-h-Schritte bis +48 h · Gitter " + stepLabel + "° (" + g.locations + " Punkte)";
  }

  function updateAttr(){
    var attr = $("radarAttr");
    if(!attr) return;
    attr.innerHTML = gridCaption(state.grid) + ". " +
      '<a href="https://open-meteo.com/" rel="noopener">Weather data by Open-Meteo.com</a>, ICON von DWD, ' +
      '<a href="https://creativecommons.org/licenses/by/4.0/" rel="noopener">CC BY 4.0</a>. ' +
      'Karte: © <a href="https://www.openstreetmap.org/copyright" rel="noopener">OpenStreetMap</a>.';
  }

  function setView(name){
    var v = VIEWS[name] || VIEWS.alps;
    var next = state.grids[v.domain];
    if(!next){
      if(v.domain === "europe") showFallback("Europa-Vorschau derzeit nicht verfügbar.");
      return;
    }
    var fall = $("radarFall");
    if(fall && v.domain === "europe") fall.hidden = true;
    if(state.domain !== v.domain){
      stopPlay();
      state.domain = v.domain;
      state.grid = next;
      state.index = Math.min(state.index, state.grid.times.length - 1);
      if(state.overlay && state.map){
        state.map.removeLayer(state.overlay);
        state.overlay = null;
      }
      updateAttr();
    }
    state.view = name in VIEWS ? name : "alps";
    if(state.map){
      if(state.view === "europe"){
        state.map.invalidateSize();
        state.map.fitBounds([[state.grid.south, state.grid.west], [state.grid.north, state.grid.east]], { padding: [8, 8] });
      }else{
        state.map.setView([v.lat, v.lon], v.zoom);
      }
    }
    document.querySelectorAll("#radar .radarViews button").forEach(function(btn){
      var on = btn.getAttribute("data-view") === state.view;
      btn.classList.toggle("on", on);
      btn.setAttribute("aria-pressed", on ? "true" : "false");
    });
    var sub = $("radarSub");
    if(sub) sub.textContent = "nächste 48 Stunden · " + v.label;
    var mapEl = $("radarMap");
    if(mapEl) mapEl.setAttribute("aria-label", "Vorschaukarte " + v.label);
    if(state.grid) showFrame(state.index);
  }

  function showFrame(i){
    var g = state.grid;
    if(!g || !g.times.length || !state.map) return;
    state.index = Math.max(0, Math.min(i, g.times.length - 1));
    var url = drawFrame(state.index);
    var bounds = [[g.south, g.west], [g.north, g.east]];
    if(!state.overlay){
      state.overlay = window.L.imageOverlay(url, bounds, { opacity: 1, interactive: false }).addTo(state.map);
    }else{
      state.overlay.setUrl(url);
      state.overlay.setBounds(bounds);
    }
    var slider = $("radarSlider");
    if(slider){
      slider.max = String(g.times.length - 1);
      slider.value = String(state.index);
    }
    var timeEl = $("radarTime");
    var model = (g.models && g.models[state.index]) ? g.models[state.index] : (g.model || "");
    var hours = (g.precip_hours && g.precip_hours[state.index]) ? g.precip_hours[state.index] : 2;
    if(timeEl) timeEl.textContent = stamp(g.times[state.index]) + (model ? " · " + model : "") + (hours === 1 ? " · 1 h" : "");
  }

  function stopPlay(){
    state.playing = false;
    if(state.timer){ clearInterval(state.timer); state.timer = null; }
    var btn = $("radarPlay");
    if(btn){ btn.textContent = "Abspielen"; btn.setAttribute("aria-pressed", "false"); }
  }

  function startPlay(){
    if(!state.grid || state.grid.times.length < 2) return;
    state.playing = true;
    var btn = $("radarPlay");
    if(btn){ btn.textContent = "Pause"; btn.setAttribute("aria-pressed", "true"); }
    if(state.timer) clearInterval(state.timer);
    state.timer = setInterval(function(){
      showFrame((state.index + 1) % state.grid.times.length);
    }, PLAY_MS);
  }

  function bindUi(){
    var play = $("radarPlay");
    if(play) play.addEventListener("click", function(){
      if(state.playing) stopPlay(); else startPlay();
    });
    var slider = $("radarSlider");
    if(slider) slider.addEventListener("input", function(){
      stopPlay();
      showFrame(Number(slider.value) || 0);
    });
    document.querySelectorAll("#radar .radarViews button").forEach(function(btn){
      btn.addEventListener("click", function(){ setView(btn.getAttribute("data-view")); });
    });
    document.querySelectorAll("#radar .radarLayers button").forEach(function(btn){
      btn.addEventListener("click", function(){
        var layer = btn.getAttribute("data-layer");
        if(layer === "rain") state.showRain = !state.showRain;
        if(layer === "cloud") state.showCloud = !state.showCloud;
        var on = layer === "rain" ? state.showRain : state.showCloud;
        btn.setAttribute("aria-pressed", on ? "true" : "false");
        btn.classList.toggle("on", on);
        showFrame(state.index);
      });
    });
  }

  function ensureMap(){
    if(state.map) return;
    state.map = window.L.map("radarMap", { zoomControl: true, attributionControl: true, minZoom: 2, maxZoom: 10 });
    window.L.tileLayer("https://tile.openstreetmap.org/{z}/{x}/{y}.png", {
      maxZoom: 10,
      attribution: "&copy; OpenStreetMap"
    }).addTo(state.map);
    setView("alps");
  }

  function start(){
    if(state.started || state.loading) return;
    state.loading = true;
    var fall = $("radarFall");
    if(fall) fall.hidden = true;
    var loadBtn = $("radarLoad");
    if(loadBtn) loadBtn.disabled = true;
    Promise.resolve()
      .then(loadCss)
      .then(loadScript)
      .then(function(){
        return fetchGrid("data/forecast_map.json");
      })
      .then(function(grid){
        state.grids.alps = grid;
        state.grid = grid;
        state.domain = "alps";
        return fetchGrid("data/forecast_map_europe.json").then(function(eu){
          state.grids.europe = eu;
        }).catch(function(){
          state.grids.europe = null;
        });
      })
      .then(function(){
        ensureMap();
        var ui = $("radarUi");
        if(ui) ui.hidden = false;
        var idle = $("radarIdle");
        if(idle) idle.hidden = true;
        if(loadBtn) loadBtn.hidden = true;
        updateAttr();
        bindUi();
        showFrame(0);
        setTimeout(function(){ if(state.map) state.map.invalidateSize(); }, 60);
        state.started = true;
      })
      .catch(function(){
        showFallback("Vorschaukarte derzeit nicht verfügbar. Bitte später erneut versuchen.");
        if(loadBtn){ loadBtn.disabled = false; loadBtn.hidden = false; }
      })
      .then(function(){ state.loading = false; });
  }

  function boot(){
    var sec = $("radar");
    var btn = $("radarLoad");
    if(!sec) return;
    if(btn) btn.addEventListener("click", start);
    if("IntersectionObserver" in window){
      var io = new IntersectionObserver(function(entries){
        entries.forEach(function(en){
          if(en.isIntersecting){ start(); io.disconnect(); }
        });
      }, { rootMargin: "120px" });
      io.observe(sec);
    }
  }

  if(document.readyState === "loading") document.addEventListener("DOMContentLoaded", boot);
  else boot();

  window.wxRadarDebug = function(){
    return {
      started: state.started,
      frames: state.grid ? state.grid.times.length : 0,
      index: state.index,
      playing: state.playing,
      rain: state.showRain,
      cloud: state.showCloud,
      time: state.grid && state.grid.times[state.index] ? state.grid.times[state.index] : null,
      model: state.grid ? state.grid.model : null,
      run: state.grid ? state.grid.run : null,
      view: state.view,
      domain: state.domain,
      locations: state.grid ? state.grid.locations : null,
      step: state.grid ? state.grid.dlat : null
    };
  };
})();
