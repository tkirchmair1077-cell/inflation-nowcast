/* Client-side free location: Open-Meteo geocoding + multi-model blend. No API tokens. */
(function(){
  "use strict";

  var DET = [
    ["icon_d2", "ICON-D2"],
    ["meteoswiss_icon_ch1", "ICON-CH1"],
    ["meteofrance_arome_france_hd", "AROME-HD"],
    ["meteoswiss_icon_ch2", "ICON-CH2"],
    ["icon_eu", "ICON-EU"],
    ["ecmwf_ifs", "ECMWF IFS"],
    ["ecmwf_aifs025_single", "AIFS"],
    ["meteofrance_arpege_europe", "ARPEGE-EU"],
    ["gfs_seamless", "GFS"],
    ["italia_meteo_arpae_icon_2i", "ICON-2I"]
  ];
  var EXT = [
    ["ecmwf_aifs025_single", "ECMWF AIFS", "AI"],
    ["ecmwf_ifs025", "ECMWF IFS", "physics"],
    ["gfs_seamless", "GFS", "physics"],
    ["icon_global", "ICON global", "physics"],
    ["gem_global", "GEM", "physics"]
  ];
  var LAB = {};
  DET.forEach(function(m){ LAB[m[0]] = m[1]; });
  EXT.forEach(function(m){ LAB[m[0]] = m[1]; });
  LAB.geosphere_nwp_1km = "GeoSphere 1 km";
  LAB.ecmwf_ifs025 = "ECMWF IFS 0.25";
  LAB.icon_global = "ICON global";
  LAB.gem_global = "GEM";

  var SURF = "temperature_2m,apparent_temperature,snowfall,precipitation,freezing_level_height,cloud_cover,cloud_cover_low,relative_humidity_2m,sunshine_duration,wind_gusts_10m,wind_direction_10m";
  var STORE_KEY = "wx_free_places_v1";
  var WEIGHTS = null;
  var DACH = {lat0: 45.8, lat1: 48.5, lon0: 5.9, lon1: 16.5};
  var ALPS = {lat0: 45.5, lat1: 48.0, lon0: 5.5, lon1: 16.0};
  var MED = {lat0: 35.0, lat1: 44.5, lon0: -1.0, lon1: 20.0};
  var ITALY = {lat0: 35.0, lat1: 47.8, lon0: 6.0, lon1: 19.0};
  var CWE = {lat0: 42.0, lat1: 55.0, lon0: -5.0, lon1: 20.0};
  var GEO_BBOX = {lat0: 43.002, lat1: 51.498, lon0: 5.0317, lon1: 22.568};

  /* Coarse coastline samples (lat, lon). Distance is the minimum haversine to these points.
     Unknown / failed checks are treated as not med_coast. */
  var COAST = [
    [43.3, -8.4], [43.4, -3.8], [43.5, -1.5], [44.6, -1.2], [46.2, -1.2], [47.3, -2.5], [48.4, -4.5],
    [48.6, -2.0], [49.5, 0.1], [50.9, 1.6], [51.5, 3.5], [52.5, 4.6], [53.5, 6.8], [54.0, 8.5],
    [55.0, 8.4], [54.3, 10.1], [54.2, 12.1], [54.5, 13.4],
    [36.0, -5.6], [36.5, -4.4], [36.7, -2.5], [37.2, -1.8], [38.3, -0.5], [39.5, -0.3], [40.0, 0.0],
    [41.1, 1.2], [41.4, 2.2], [42.3, 3.2], [43.1, 3.1], [43.3, 5.4], [43.1, 6.0], [43.7, 7.3],
    [44.4, 8.9], [44.1, 9.8], [43.5, 10.3], [42.9, 10.5], [42.4, 11.2], [41.9, 12.2], [41.2, 13.6],
    [40.8, 14.3], [40.6, 14.8], [40.0, 15.3], [39.3, 16.1], [38.9, 16.6], [38.1, 15.6], [37.5, 15.1],
    [37.1, 15.3], [36.7, 14.8], [37.5, 12.6], [38.0, 12.5], [38.2, 13.3], [38.1, 15.0],
    [41.07, 9.53], [40.92, 9.50], [41.13, 9.40], [40.83, 8.40], [40.56, 8.32], [39.90, 8.59],
    [39.22, 9.12], [39.21, 9.38], [40.12, 9.68], [40.73, 9.70], [41.00, 8.80],
    [42.70, 9.45], [42.15, 9.50], [41.92, 8.74], [41.59, 9.28], [42.57, 8.76],
    [45.65, 13.77], [45.55, 13.73], [44.87, 13.85], [44.12, 15.23], [43.51, 16.44], [42.65, 18.09],
    [42.10, 19.10], [41.32, 19.45], [40.47, 19.49], [39.62, 19.92], [38.25, 21.73], [37.94, 23.65],
    [37.08, 25.15], [36.40, 25.40], [35.34, 25.13], [35.51, 24.02],
    [36.80, 10.18], [37.27, 9.87], [36.85, 7.75], [36.75, 3.06], [35.70, -0.64], [35.20, -2.93]
  ];

  function $(id){ return document.getElementById(id); }
  function ok(v){ return v !== null && v !== undefined && !Number.isNaN(v) && isFinite(v); }
  function r1(x, n){ if(!ok(x)) return null; var f = Math.pow(10, n == null ? 1 : n); var v = Math.round(x * f) / f; return n === 0 ? Math.round(x) : v; }
  function haversine(lat1, lon1, lat2, lon2){
    var R = 6371, p1 = lat1 * Math.PI / 180, p2 = lat2 * Math.PI / 180;
    var dp = (lat2 - lat1) * Math.PI / 180, dl = (lon2 - lon1) * Math.PI / 180;
    var a = Math.sin(dp / 2) * Math.sin(dp / 2) + Math.cos(p1) * Math.cos(p2) * Math.sin(dl / 2) * Math.sin(dl / 2);
    return 2 * R * Math.asin(Math.min(1, Math.sqrt(a)));
  }
  function inBox(lat, lon, b){ return lat >= b.lat0 && lat <= b.lat1 && lon >= b.lon0 && lon <= b.lon1; }
  function distSea(lat, lon){
    var best = Infinity;
    for(var i = 0; i < COAST.length; i++){
      var d = haversine(lat, lon, COAST[i][0], COAST[i][1]);
      if(d < best) best = d;
    }
    return isFinite(best) ? best : null;
  }
  function terrainClass(lat, lon, elev){
    var sea = distSea(lat, lon);
    if(inBox(lat, lon, ALPS) && elev >= 1200) return {cls: "alpine_high", sea: sea};
    if(inBox(lat, lon, ALPS) && elev < 1200) return {cls: "alpine_valley", sea: sea};
    if(inBox(lat, lon, MED) && elev < 300 && sea != null && sea <= 30) return {cls: "med_coast", sea: sea};
    if(inBox(lat, lon, CWE) && !inBox(lat, lon, ALPS) && elev < 900 && sea != null && sea > 30) return {cls: "lowland_lake", sea: sea};
    return {cls: "other", sea: sea};
  }
  function siteDomainOk(site, lat, lon){
    if(site.domain === "italy_med") return inBox(lat, lon, ITALY);
    return inBox(lat, lon, DACH);
  }
  function chooseWeights(lat, lon, elev){
    var t = terrainClass(lat, lon, elev);
    var sites = WEIGHTS.locations || {};
    var rules = WEIGHTS.free_location_rules || {};
    var steps = rules.steps || [];
    var p1 = steps[0] || {};
    var best = null;
    Object.keys(sites).forEach(function(id){
      var s = sites[id];
      if(!s || s.terrain_class !== t.cls) return;
      if(!siteDomainOk(s, lat, lon)) return;
      var c = s.coords || {};
      var dist = haversine(lat, lon, c.lat, c.lon);
      var dz = Math.abs(elev - (c.elev_m || 0));
      var maxD = (p1.max_distance_km || {})[t.cls];
      var maxZ = (p1.max_abs_elev_diff_m || {})[t.cls];
      if(maxD == null || maxZ == null) return;
      if(dist <= maxD && dz <= maxZ && (!best || dist < best.dist)) best = {id: id, dist: dist, dz: dz, site: s};
    });
    if(best){
      return {source: "inherited", from: best.id, fromName: best.id, weights: best.site, terrain: t, dist: best.dist, priority: 1};
    }
    var p2 = steps[1] || {};
    if(inBox(lat, lon, DACH)){
      var near = null;
      ["lech", "kufstein", "thalwil"].forEach(function(id){
        var s = sites[id]; if(!s) return;
        var c = s.coords || {};
        var dist = haversine(lat, lon, c.lat, c.lon);
        var dz = Math.abs(elev - (c.elev_m || 0));
        if(dist <= (p2.max_distance_km || 100) && dz <= (p2.max_abs_elev_diff_m || 500) && (!near || dist < near.dist))
          near = {id: id, dist: dist, dz: dz, site: s};
      });
      if(near) return {source: "inherited", from: near.id, fromName: near.id, weights: near.site, terrain: t, dist: near.dist, priority: 2};
    }
    return {source: "default", from: null, weights: WEIGHTS.default, terrain: t, dist: null, priority: 3};
  }
  function wtab(choice, block){ return (choice.weights && choice.weights[block]) || {}; }
  function wavg(pairs){
    var s = 0, w = 0;
    pairs.forEach(function(p){ if(ok(p[0]) && p[1] > 0){ s += p[0] * p[1]; w += p[1]; } });
    return w ? s / w : null;
  }
  function circAvg(pairs){
    var s = 0, c = 0, w = 0;
    pairs.forEach(function(p){
      if(!ok(p[0]) || !(p[1] > 0)) return;
      s += p[1] * Math.sin(p[0] * Math.PI / 180);
      c += p[1] * Math.cos(p[0] * Math.PI / 180);
      w += p[1];
    });
    if(!w) return null;
    return (Math.atan2(s, c) * 180 / Math.PI + 360) % 360;
  }
  function compass(d){
    if(!ok(d)) return null;
    return ["N", "NE", "E", "SE", "S", "SW", "W", "NW"][Math.floor(((d + 22.5) % 360) / 45)];
  }
  function zurichToday(){
    var parts = new Intl.DateTimeFormat("en-CA", {timeZone: "Europe/Zurich", year: "numeric", month: "2-digit", day: "2-digit"}).formatToParts(new Date());
    var p = {}; parts.forEach(function(x){ p[x.type] = x.value; });
    return p.year + "-" + p.month + "-" + p.day;
  }
  function addDays(iso, n){
    var p = iso.split("-").map(Number);
    var x = new Date(Date.UTC(p[0], p[1] - 1, p[2] + n));
    return x.toISOString().slice(0, 10);
  }
  function solarIsDay(lat, lon, isoStamp){
    var when = new Date(isoStamp + ":00+01:00");
    var doy = Math.floor((Date.UTC(when.getUTCFullYear(), when.getUTCMonth(), when.getUTCDate()) - Date.UTC(when.getUTCFullYear(), 0, 0)) / 864e5);
    var hour = when.getUTCHours() + when.getUTCMinutes() / 60;
    var g = 2 * Math.PI / 365 * (doy - 1 + (hour - 12) / 24);
    var eqtime = 229.18 * (0.000075 + 0.001868 * Math.cos(g) - 0.032077 * Math.sin(g) - 0.014615 * Math.cos(2 * g) - 0.040849 * Math.sin(2 * g));
    var decl = 0.006918 - 0.399912 * Math.cos(g) + 0.070257 * Math.sin(g) - 0.006758 * Math.cos(2 * g) + 0.000907 * Math.sin(2 * g) - 0.002697 * Math.cos(3 * g) + 0.00148 * Math.sin(3 * g);
    var tst = hour * 60 + eqtime + 4 * lon;
    var ha = (tst / 4 - 180) * Math.PI / 180;
    var latr = lat * Math.PI / 180;
    var cz = Math.sin(latr) * Math.sin(decl) + Math.cos(latr) * Math.cos(decl) * Math.cos(ha);
    return Math.asin(Math.max(-1, Math.min(1, cz))) * 180 / Math.PI > -0.833;
  }
  async function getJSON(url, ms){
    var last = null;
    for(var attempt = 0; attempt < 4; attempt++){
      var ctl = typeof AbortController === "function" ? new AbortController() : null;
      var to = ctl ? setTimeout(function(){ ctl.abort(); }, ms || 25000) : null;
      try{
        var r = await fetch(url, {cache: "no-store", signal: ctl ? ctl.signal : undefined});
        if(r.status === 429){
          last = new Error("HTTP 429");
          await new Promise(function(res){ setTimeout(res, 1500 + attempt * 2000); });
          continue;
        }
        if(!r.ok) throw new Error("HTTP " + r.status);
        return await r.json();
      }catch(e){
        last = e;
        if(attempt === 3) throw e;
        await new Promise(function(res){ setTimeout(res, 800 + attempt * 800); });
      } finally { if(to) clearTimeout(to); }
    }
    throw last || new Error("fetch failed");
  }
  function series(h, k, n){
    var a = h && h[k];
    var out = [];
    for(var i = 0; i < n; i++) out.push(a && i < a.length && a[i] != null ? Number(a[i]) : null);
    return out;
  }
  function agg(arr, mode){
    var NB = 60, out = [];
    for(var b = 0; b < NB; b++){
      if(2 * b + 2 >= arr.length){ out.push(null); continue; }
      if(mode === "sum"){
        var v1 = arr[2 * b + 1], v2 = arr[2 * b + 2];
        out.push(ok(v1) && ok(v2) ? v1 + v2 : null);
      } else if(mode === "mean"){
        var vs = [arr[2 * b], arr[2 * b + 1], arr[2 * b + 2]].filter(ok);
        out.push(vs.length >= 2 ? vs.reduce(function(s, x){ return s + x; }, 0) / vs.length : null);
      } else if(mode === "max"){
        var vm = [arr[2 * b + 1], arr[2 * b + 2]].filter(ok);
        out.push(vm.length ? Math.max.apply(null, vm) : null);
      } else {
        var vc = [arr[2 * b], arr[2 * b + 1], arr[2 * b + 2]].filter(ok);
        if(vc.length < 2){ out.push(null); continue; }
        var ss = 0, cc = 0;
        vc.forEach(function(v){ ss += Math.sin(v * Math.PI / 180); cc += Math.cos(v * Math.PI / 180); });
        out.push((Math.atan2(ss / vc.length, cc / vc.length) * 180 / Math.PI + 360) % 360);
      }
    }
    return out;
  }
  function snowFallback(sn, pr, t){
    if(sn.some(ok)) return sn;
    return pr.map(function(p, i){
      if(!ok(p) || !ok(t[i])) return null;
      var f = Math.max(0, Math.min(1, (1.5 - t[i]) / 1.5));
      return p * f;
    });
  }
  function visOf(low, cld, rh){
    low = low || 0; cld = cld || 0; rh = rh || 0;
    if(low >= 85 && rh >= 90) return "Fog/Whiteout";
    if(low >= 65 && rh >= 85) return "Flat Light";
    if(low >= 35 || cld >= 85) return "Mixed";
    return "Clear";
  }
  function symOf(rec){
    var snow = rec.sn || 0, rain = rec.rn || 0, sun = rec.sun || 0;
    var windy = (rec.g || 0) >= 50;
    if(snow >= 0.3 && windy) return "wind_snow";
    if(rain >= 0.2 && snow >= 0.2 && (rec.t == null || rec.t > -1)) return "rain_mix";
    if(rain >= 0.2 && snow >= 0.2) return snow >= 1.5 ? "heavy_snow" : "light_snow";
    if(rain >= 0.3 && snow < 0.2) return "rain";
    if(snow >= 1.5) return "heavy_snow";
    if(snow >= 0.3) return "light_snow";
    if(rec.vis === "Fog/Whiteout" || rec.vis === "Flat Light") return "fog";
    if(rec.dl && sun >= 84 && ((rec.c || 0) < 60 || (rec.cl || 0) < 25)) return "sun";
    if(!rec.dl && (rec.c || 0) < 35) return "clear_night";
    if(rec.dl && sun >= 36) return "partly_cloudy";
    if(!rec.dl && (rec.c || 0) < 75) return "partly_cloudy";
    if((rec.c || 0) >= 75 || (rec.cl || 0) >= 50) return "cloudy";
    return "partly_cloudy";
  }
  function modelHasTemp(row){
    var t = row && row.hourly && row.hourly.temperature_2m;
    return Array.isArray(t) && t.some(function(v){ return v != null; });
  }
  function sliceModel(j, model, multi){
    if(!j || !j.hourly) return null;
    if(!multi) return modelHasTemp(j) ? j : null;
    var h = {time: j.hourly.time || []};
    var keys = SURF.split(",");
    var any = false;
    keys.forEach(function(k){
      var arr = j.hourly[k + "_" + model];
      if(!arr && j.hourly[k] && !multi) arr = j.hourly[k];
      h[k] = arr || [];
      if(k === "temperature_2m" && h[k].some(function(v){ return v != null; })) any = true;
    });
    return any ? {hourly: h, elevation: j.elevation} : null;
  }
  async function fetchModels(lat, lon, elev, models, start, end){
    var url = "https://api.open-meteo.com/v1/forecast?latitude=" + lat + "&longitude=" + lon + "&elevation=" + elev +
      "&hourly=" + SURF + "&models=" + models.join(",") + "&timezone=Europe%2FZurich&start_date=" + start + "&end_date=" + end + "&wind_speed_unit=kmh";
    try{
      var j = await getJSON(url, 30000);
      var out = {};
      models.forEach(function(m){
        var row = sliceModel(j, m, models.length > 1);
        if(row) out[m] = row;
      });
      return out;
    }catch(e){
      var out = {};
      for(var i = 0; i < models.length; i++){
        var one = "https://api.open-meteo.com/v1/forecast?latitude=" + lat + "&longitude=" + lon + "&elevation=" + elev +
          "&hourly=" + SURF + "&models=" + models[i] + "&timezone=Europe%2FZurich&start_date=" + start + "&end_date=" + end + "&wind_speed_unit=kmh";
        try{
          var row = sliceModel(await getJSON(one, 25000), models[i], false);
          if(row) out[models[i]] = row;
        }catch(e2){}
      }
      return out;
    }
  }
  async function fetchGeo(lat, lon, start){
    if(!inBox(lat, lon, GEO_BBOX)) return null;
    var url = "https://dataset.api.hub.geosphere.at/v1/timeseries/forecast/nwp-v2-1h-1km?lat_lon=" + lat + "," + lon +
      "&parameters=2t,sf,rain,snowlmt,10fg,10u,10v,sund,tcc,2r,tp";
    try{
      var j = await getJSON(url, 25000);
      var P = j.features && j.features[0] && j.features[0].properties && j.features[0].properties.parameters;
      if(!P || !P["2t"]) return null;
      var times = (j.timestamps || []).map(function(t){
        var d = new Date(t);
        var parts = new Intl.DateTimeFormat("en-CA", {timeZone: "Europe/Zurich", year: "numeric", month: "2-digit", day: "2-digit", hour: "2-digit", minute: "2-digit", hourCycle: "h23"}).formatToParts(d);
        var p = {}; parts.forEach(function(x){ p[x.type] = x.value; });
        return p.year + "-" + p.month + "-" + p.day + "T" + p.hour + ":" + p.minute;
      });
      function col(key, scale){
        var data = (P[key] && P[key].data) || [];
        return times.map(function(_, i){ var v = data[i]; return v == null ? null : Number(v) * (scale || 1); });
      }
      var u = col("10u"), v = col("10v");
      var gust = col("10fg", 3.6);
      var wdir = u.map(function(uu, i){
        if(uu == null || v[i] == null || (uu === 0 && v[i] === 0)) return null;
        return (270 - Math.atan2(v[i], uu) * 180 / Math.PI + 360) % 360;
      });
      var hourly = {
        time: times,
        temperature_2m: col("2t"),
        snowfall: col("sf").map(function(x){ return x == null ? null : Math.max(0, x) * 0.7; }),
        precipitation: col("tp").map(function(x){ return x == null ? null : Math.max(0, x); }),
        sunshine_duration: col("sund").map(function(x){ return x == null ? null : Math.min(3600, Math.max(0, x)); }),
        wind_gusts_10m: gust,
        wind_direction_10m: wdir,
        cloud_cover: col("tcc"),
        relative_humidity_2m: col("2r"),
        apparent_temperature: col("2t"),
        freezing_level_height: times.map(function(){ return null; }),
        cloud_cover_low: times.map(function(){ return null; })
      };
      return {hourly: hourly};
    }catch(e){ return null; }
  }
  function packModel(row){
    var h = row.hourly || {};
    var n = (h.time || []).length;
    var t = series(h, "temperature_2m", n);
    var pr = series(h, "precipitation", n);
    var sn = snowFallback(series(h, "snowfall", n), pr, t);
    var d = {
      time: h.time || [],
      temperature_2m: agg(t, "mean"),
      apparent_temperature: agg(series(h, "apparent_temperature", n).map(function(v, i){ return ok(v) ? v : t[i]; }), "mean"),
      snowfall: agg(sn, "sum"),
      precipitation: agg(pr, "sum"),
      relative_humidity_2m: agg(series(h, "relative_humidity_2m", n), "mean"),
      cloud_cover: agg(series(h, "cloud_cover", n), "mean"),
      cloud_cover_low: agg(series(h, "cloud_cover_low", n), "mean"),
      sunshine_duration: agg(series(h, "sunshine_duration", n), "sum"),
      wind_gusts_10m: agg(series(h, "wind_gusts_10m", n), "max"),
      wind_direction_10m: agg(series(h, "wind_direction_10m", n), "circ"),
      freezing_level_height: agg(series(h, "freezing_level_height", n), "mean"),
      raw: h
    };
    d.rain = d.precipitation.map(function(p, i){ return ok(p) ? Math.max(0, p - (ok(d.snowfall[i]) ? d.snowfall[i] : 0)) : null; });
    if(!d.freezing_level_height.some(ok)){
      d.fl = d.temperature_2m.map(function(tt){ return ok(tt) ? Math.max(0, /* elev filled later */ tt) : null; });
      d.flDerived = true;
    } else {
      d.fl = d.freezing_level_height;
      d.flDerived = false;
    }
    return d;
  }
  function blendBlock(models, choice, day, getter, circ){
    var block = day <= 1 ? "d12" : "d35";
    var W = wtab(choice, block);
    if(day <= 1 && choice && choice.from === "lech"){
      var icon = getter("icon_d2");
      if(ok(icon)) return icon;
      W = (choice.weights && choice.weights.d12_fallback) || W;
    }
    var pairs = [];
    models.forEach(function(m){
      var v = getter(m);
      var w = W[m];
      if(ok(v) && w > 0) pairs.push([v, w]);
    });
    return circ ? circAvg(pairs) : wavg(pairs);
  }
  function buildForecast(place, raw, choice, start){
    var elevId = String(Math.round(place.elev));
    var days = [];
    for(var i = 0; i < 5; i++){
      var iso = addDays(start, i);
      var dt = new Date(iso + "T12:00:00Z");
      var wd = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][dt.getUTCDay()];
      days.push({date: iso, dd: iso.slice(8), label: wd + " " + Number(iso.slice(8)) + " " + dt.toLocaleString("en", {month: "short", timeZone: "UTC"}), short: wd + " " + Number(iso.slice(8))});
    }
    var models = Object.keys(raw);
    models.forEach(function(m){
      if(raw[m].flDerived){
        raw[m].fl = raw[m].temperature_2m.map(function(tt){ return ok(tt) ? Math.max(0, place.elev + tt / 6.5 * 1000) : null; });
      }
    });
    var blocks = [];
    var fl = [], flModels = [];
    var now = new Date();
    for(var b = 0; b < 60; b++){
      var day = Math.floor(b / 12);
      var hb = (b % 12) * 2;
      var date = days[day].date;
      var rec = {b: String(hb).padStart(2, "0") + "–" + String(hb + 2).padStart(2, "0"), d: date.slice(8), date: date, sh: hb, ski: false};
      var endLocal = date + "T" + String(hb + 2).padStart(2, "0") + ":00";
      rec.past = false;
      rec.t = r1(blendBlock(models, choice, day, function(m){ return raw[m].temperature_2m[b]; }));
      rec.feels = r1(blendBlock(models, choice, day, function(m){ return raw[m].apparent_temperature[b]; }));
      rec.sn = r1(blendBlock(models, choice, day, function(m){ return raw[m].snowfall[b]; }));
      rec.rn = r1(blendBlock(models, choice, day, function(m){ return raw[m].rain[b]; }));
      rec.pr = r1(blendBlock(models, choice, day, function(m){ return raw[m].precipitation[b]; }));
      rec.c = r1(blendBlock(models, choice, day, function(m){ return raw[m].cloud_cover[b]; }), 0);
      rec.cl = r1(blendBlock(models, choice, day, function(m){ return raw[m].cloud_cover_low[b]; }), 0);
      rec.rh = r1(blendBlock(models, choice, day, function(m){ return raw[m].relative_humidity_2m[b]; }), 0);
      var sunS = blendBlock(models, choice, day, function(m){ return raw[m].sunshine_duration[b]; });
      rec.sun = ok(sunS) ? Math.round(sunS / 60) : null;
      rec.g = r1(blendBlock(models, choice, day, function(m){ return raw[m].wind_gusts_10m[b]; }), 0);
      rec.wd = r1(blendBlock(models, choice, day, function(m){ return raw[m].wind_direction_10m[b]; }, true), 0);
      rec.wc = compass(rec.wd);
      rec.dl = solarIsDay(place.lat, place.lon, date + "T" + String(hb + 1).padStart(2, "0") + ":00");
      var tv = models.map(function(m){ return raw[m].temperature_2m[b]; }).filter(ok);
      rec.tmin = tv.length ? r1(Math.min.apply(null, tv)) : null;
      rec.tmax = tv.length ? r1(Math.max.apply(null, tv)) : null;
      rec.nm = tv.length;
      rec.m = [];
      models.forEach(function(m){
        if(!ok(raw[m].temperature_2m[b])) return;
        rec.m.push([LAB[m] || m, r1(raw[m].temperature_2m[b]), r1(raw[m].snowfall[b]), r1(raw[m].rain[b]), r1(raw[m].wind_gusts_10m[b], 0), r1(raw[m].cloud_cover_low[b], 0), ok(raw[m].sunshine_duration[b]) ? Math.round(raw[m].sunshine_duration[b] / 60) : null]);
      });
      rec.n = 0; rec.tp10 = rec.tp50 = rec.tp90 = rec.sp10 = rec.sp90 = rec.pop = null;
      rec.vis = visOf(rec.cl, rec.c, rec.rh);
      rec.sym = symOf(rec);
      var dr = rec.tmin != null && rec.tmax != null ? rec.tmax - rec.tmin : null;
      rec.conf = dr == null ? null : (dr <= 3 ? "High" : dr > 6 ? "Low" : "Med");
      rec.spread = null;
      blocks.push(rec);
      var flv = blendBlock(models.filter(function(m){ return m !== "geosphere_nwp_1km"; }), choice, day, function(m){ return raw[m].fl[b]; });
      var fls = models.filter(function(m){ return m !== "geosphere_nwp_1km"; }).map(function(m){ return raw[m].fl[b]; }).filter(ok);
      fl.push([r1(flv, 0), fls.length ? r1(Math.min.apply(null, fls), 0) : null, fls.length ? r1(Math.max.apply(null, fls), 0) : null]);
      var fm = {};
      models.forEach(function(m){ if(m !== "geosphere_nwp_1km" && ok(raw[m].fl[b])) fm[LAB[m] || m] = r1(raw[m].fl[b], 0); });
      flModels.push(fm);
    }
    var hourly = {date: start, step_h: 1, models: models.map(function(m){ return LAB[m] || m; }), elev: {}};
    hourly.elev[elevId] = [];
    var raw0 = models.length ? raw[models[0]].raw : {time: []};
    var ix = {};
    (raw0.time || []).forEach(function(t, i){ ix[t] = i; });
    /* rebuild hourly index per model */
    for(var hh = 0; hh < 24; hh++){
      var s0 = start + "T" + String(hh).padStart(2, "0") + ":00";
      var s1 = hh < 23 ? start + "T" + String(hh + 1).padStart(2, "0") + ":00" : addDays(start, 1) + "T00:00";
      function at(m, key, stamp){
        var h = raw[m].raw, arr = h[key], times = h.time || [];
        var i = times.indexOf(stamp);
        return i >= 0 && arr && arr[i] != null ? Number(arr[i]) : null;
      }
      var recH = {h: hh};
      recH.t = r1(blendBlock(models, choice, 0, function(m){ return at(m, "temperature_2m", s0); }));
      recH.feels = r1(blendBlock(models, choice, 0, function(m){ var v = at(m, "apparent_temperature", s0); return ok(v) ? v : at(m, "temperature_2m", s0); }));
      var sn = blendBlock(models, choice, 0, function(m){
        var v = at(m, "snowfall", s1);
        if(ok(v)) return v;
        var p = at(m, "precipitation", s1), t = at(m, "temperature_2m", s0);
        if(!ok(p) || !ok(t)) return null;
        return p * Math.max(0, Math.min(1, (1.5 - t) / 1.5));
      });
      var pr = blendBlock(models, choice, 0, function(m){ return at(m, "precipitation", s1); });
      recH.sn = r1(sn); recH.pr = r1(pr);
      recH.rn = ok(pr) ? r1(Math.max(0, pr - (ok(sn) ? sn : 0))) : null;
      recH.c = r1(blendBlock(models, choice, 0, function(m){ return at(m, "cloud_cover", s0); }), 0);
      recH.cl = r1(blendBlock(models, choice, 0, function(m){ return at(m, "cloud_cover_low", s0); }), 0);
      recH.rh = r1(blendBlock(models, choice, 0, function(m){ return at(m, "relative_humidity_2m", s0); }), 0);
      recH.g = r1(blendBlock(models, choice, 0, function(m){ return at(m, "wind_gusts_10m", s0); }), 0);
      var sunH = blendBlock(models, choice, 0, function(m){ return at(m, "sunshine_duration", s1); });
      recH.sun = ok(sunH) ? Math.round(sunH / 60) : null;
      recH.dl = solarIsDay(place.lat, place.lon, start + "T" + String(hh).padStart(2, "0") + ":30");
      recH.nm = models.filter(function(m){ return ok(at(m, "temperature_2m", s0)); }).length;
      recH.vis = visOf(recH.cl, recH.c, recH.rh);
      recH.sym = symOf(recH);
      hourly.elev[elevId].push(recH);
    }
    var daily = [];
    var cumArr = [], csum = 0;
    days.forEach(function(d, di){
      var idx = [];
      for(var k = di * 12; k < di * 12 + 12; k++) idx.push(k);
      var bl = idx.map(function(i){ return blocks[i]; });
      var ts = bl.map(function(x){ return x.t; }).filter(ok);
      daily.push({
        date: d.date, label: d.label,
        elev: {},
        fl_min: null, fl_max: null
      });
      daily[di].elev[elevId] = {
        snow_cm: r1(bl.reduce(function(s, x){ return s + (x.sn || 0); }, 0)),
        rain_mm: r1(bl.reduce(function(s, x){ return s + (x.rn || 0); }, 0)),
        precip_mm: r1(bl.reduce(function(s, x){ return s + (x.pr || 0); }, 0)),
        t_min: ts.length ? Math.min.apply(null, ts) : null,
        t_max: ts.length ? Math.max.apply(null, ts) : null,
        gust_max: Math.max.apply(null, bl.map(function(x){ return x.g || 0; })),
        sun_h: r1(bl.reduce(function(s, x){ return s + (x.sun || 0); }, 0) / 60),
        pop_max: 0,
        best_block: null
      };
      var fls = idx.map(function(i){ return fl[i][0]; }).filter(ok);
      daily[di].fl_min = fls.length ? Math.min.apply(null, fls) : null;
      daily[di].fl_max = fls.length ? Math.max.apply(null, fls) : null;
    });
    blocks.forEach(function(x){ csum += x.sn || 0; cumArr.push(r1(csum)); });
    var used = models.map(function(m){ return LAB[m] || m; });
    var km = models.filter(function(m){
      return ["icon_d2", "meteoswiss_icon_ch1", "meteoswiss_icon_ch2", "meteofrance_arome_france_hd", "italia_meteo_arpae_icon_2i", "geosphere_nwp_1km"].indexOf(m) >= 0;
    }).map(function(m){ return LAB[m] || m; });
    var weightLabel = choice.source === "inherited" ? ("inherited from " + choice.from) : "default";
    var note = "backtest-adjusted 31 Dec 2026 per location (OOS Nov 21–Dec 30); days 8–14 and GeoSphere 1 km not backtestable (U)";
    return {
      id: place.id, name: place.name, short: place.short || place.name, ski: false,
      lat: place.lat, lon: place.lon, generated_at: new Date().toISOString().slice(0, 16),
      timezone: "Europe/Zurich", days: days,
      elevations: [{id: elevId, elev: place.elev, label: Math.round(place.elev) + " m", short: Math.round(place.elev) + " m", lat: place.lat, lon: place.lon, ridge: false}],
      default_elev: elevId,
      blocks: (function(){ var o = {}; o[elevId] = blocks; return o; })(),
      hourly_today: hourly, fl: fl, fl_models: flModels, fl_sources: {}, ridge: null,
      daily: daily, cum: (function(){ var o = {}; o[elevId] = {cumulative_cm: cumArr, total_cm: cumArr.length ? cumArr[cumArr.length - 1] : 0}; return o; })(),
      models_used: used, models_missing: [],
      blend_weights: {
        days_1_2: labelled(choice, "d12"), days_3_5: labelled(choice, "d35"),
        days_1_7: labelled(choice, "d7"), days_8_14: labelled(choice, "d14"),
        note: note
      },
      ensemble: {model: "none", members: 0, anchor: Math.round(place.elev) + " m", note: "Free location: no ICON-D2-EPS spread; confidence uses the deterministic model range only (U)."},
      model_runs: {},
      free: true,
      quality: {
        weight_set: weightLabel,
        inherited_from: choice.from,
        terrain_class: choice.terrain.cls,
        distance_to_sea_km: choice.terrain.sea == null ? null : Math.round(choice.terrain.sea),
        km_models: km,
        station: "no station cross-check"
      }
    };
  }
  function labelled(choice, block){
    var t = wtab(choice, block), o = {};
    Object.keys(t).forEach(function(k){ o[LAB[k] || k] = t[k]; });
    return o;
  }
  async function fetchExtended(place, choice, start){
    var end = addDays(start, 13);
    var elev = {};
    var models = {};
    var available = {};
    var dailyVars = "temperature_2m_min,temperature_2m_max,precipitation_sum,snowfall_sum,rain_sum,wind_speed_10m_max,wind_gusts_10m_max,wind_direction_10m_dominant,weather_code,sunshine_duration";
    var extUrl = "https://api.open-meteo.com/v1/forecast?latitude=" + place.lat + "&longitude=" + place.lon + "&elevation=" + place.elev +
      "&daily=" + dailyVars + "&models=" + EXT.map(function(m){ return m[0]; }).join(",") +
      "&timezone=Europe%2FZurich&start_date=" + start + "&end_date=" + end + "&wind_speed_unit=kmh";
    var extJSON = null;
    try{ extJSON = await getJSON(extUrl, 30000); }catch(e){ extJSON = null; }
    function listFrom(d, key){
      var a = (d && d[key]) || [];
      var out = [];
      for(var k = 0; k < 14; k++) out.push(a[k] == null ? null : Math.round(Number(a[k]) * 10) / 10);
      return out;
    }
    for(var i = 0; i < EXT.length; i++){
      var id = EXT[i][0];
      var d = (extJSON && extJSON.daily) || {};
      var tmax = listFrom(d, "temperature_2m_max_" + id);
      if(!tmax.some(ok)){
        try{
          var one = await getJSON("https://api.open-meteo.com/v1/forecast?latitude=" + place.lat + "&longitude=" + place.lon + "&elevation=" + place.elev +
            "&daily=" + dailyVars + "&models=" + id + "&timezone=Europe%2FZurich&start_date=" + start + "&end_date=" + end + "&wind_speed_unit=kmh", 25000);
          d = one.daily || {};
          tmax = listFrom(d, "temperature_2m_max");
          if(tmax.some(ok)){
            models[id] = {
              tmin: listFrom(d, "temperature_2m_min"), tmax: tmax,
              snow_cm: listFrom(d, "snowfall_sum"), rain_mm: listFrom(d, "rain_sum"), precip_mm: listFrom(d, "precipitation_sum"),
              wind_kmh: listFrom(d, "wind_speed_10m_max"), gust_kmh: listFrom(d, "wind_gusts_10m_max"),
              wdir: listFrom(d, "wind_direction_10m_dominant"), code: listFrom(d, "weather_code"),
              sun_h: (d.sunshine_duration || []).map(function(v){ return v == null ? null : Math.round(v / 360) / 10; })
            };
            available[id] = true;
          }
        }catch(e2){}
        continue;
      }
      models[id] = {
        tmin: listFrom(d, "temperature_2m_min_" + id), tmax: tmax,
        snow_cm: listFrom(d, "snowfall_sum_" + id), rain_mm: listFrom(d, "rain_sum_" + id), precip_mm: listFrom(d, "precipitation_sum_" + id),
        wind_kmh: listFrom(d, "wind_speed_10m_max_" + id), gust_kmh: listFrom(d, "wind_gusts_10m_max_" + id),
        wdir: listFrom(d, "wind_direction_10m_dominant_" + id), code: listFrom(d, "weather_code_" + id),
        sun_h: (d["sunshine_duration_" + id] || []).map(function(v){ return v == null ? null : Math.round(v / 360) / 10; })
      };
      available[id] = true;
    }
    var days = [];
    for(var di = 0; di < 14; di++){
      var iso = addDays(start, di);
      var dt = new Date(iso + "T12:00:00Z");
      var wd = ["Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"][dt.getUTCDay()];
      days.push({date: iso, label: wd + " " + Number(iso.slice(8)) + " " + dt.toLocaleString("en", {month: "short", timeZone: "UTC"}), short: wd + " " + Number(iso.slice(8))});
    }
    var elevId = String(Math.round(place.elev));
    elev[elevId] = {models: models, fl_min: days.map(function(){ return null; }), fl_max: days.map(function(){ return null; }), fl_source: "n/a for free location daily outlook"};
    return {
      days: days,
      models: EXT.map(function(m){ return {id: m[0], label: m[1], kind: m[2], available: !!available[m[0]]}; }),
      elev: elev, spread: null, spread_model: "ECMWF AIFS ensemble", spread_anchor: Math.round(place.elev) + " m",
      note: "Days 1–14 from daily model output. Central values use d7 on days 1–7 and d14 on days 8–14, renormalised over models with data. Spread is the AIFS ensemble p10–p90 when available.",
      blend_weights: {days_1_7: labelled(choice, "d7"), days_8_14: labelled(choice, "d14")}
    };
  }
  function saveRecent(place){
    var list = [];
    try{ list = JSON.parse(localStorage.getItem(STORE_KEY) || "[]"); }catch(e){ list = []; }
    list = list.filter(function(p){ return p && p.id !== place.id; });
    list.unshift({id: place.id, name: place.name, lat: place.lat, lon: place.lon, elev: place.elev, short: place.short});
    list = list.slice(0, 5);
    try{ localStorage.setItem(STORE_KEY, JSON.stringify(list)); }catch(e){}
    return list;
  }
  function loadRecent(){
    try{ return JSON.parse(localStorage.getItem(STORE_KEY) || "[]"); }catch(e){ return []; }
  }
  async function loadWeights(){
    if(WEIGHTS) return WEIGHTS;
    WEIGHTS = await getJSON("data/blend_weights.json?v=" + Date.now(), 15000);
    return WEIGHTS;
  }
  async function buildPlace(place){
    await loadWeights();
    var start = zurichToday();
    var end = addDays(start, 5);
    var choice = chooseWeights(place.lat, place.lon, place.elev);
    var raw = {};
    var fetched = await fetchModels(place.lat, place.lon, place.elev, DET.map(function(m){ return m[0]; }), start, end);
    Object.keys(fetched).forEach(function(m){ raw[m] = packModel(fetched[m]); });
    var geo = await fetchGeo(place.lat, place.lon, start);
    if(geo) raw.geosphere_nwp_1km = packModel(geo);
    /* drop models with no positive weight in d12 or d35 */
    Object.keys(raw).forEach(function(m){
      var w12 = wtab(choice, "d12")[m] || 0, w35 = wtab(choice, "d35")[m] || 0;
      if(choice.from === "lech") w12 = Math.max(w12, ((choice.weights && choice.weights.d12_fallback) || {})[m] || 0);
      if(!(w12 > 0 || w35 > 0)) delete raw[m];
    });
    if(!Object.keys(raw).length) throw new Error("no model returned data at these coordinates");
    var obj = buildForecast(place, raw, choice, start);
    obj.extended = await fetchExtended(place, choice, start);
    return obj;
  }
  async function search(q){
    var url = "https://geocoding-api.open-meteo.com/v1/search?name=" + encodeURIComponent(q) + "&count=6&language=de&format=json";
    var j = await getJSON(url, 15000);
    return (j.results || []).map(function(r){
      var elev = r.elevation != null ? Number(r.elevation) : 0;
      var name = r.name + (r.admin1 ? ", " + r.admin1 : "") + (r.country ? " (" + r.country + ")" : "");
      return {
        id: "free:" + Number(r.latitude).toFixed(4) + ":" + Number(r.longitude).toFixed(4),
        name: name, short: r.name, lat: Number(r.latitude), lon: Number(r.longitude), elev: elev
      };
    });
  }

  window.WxFree = {
    search: search,
    buildPlace: buildPlace,
    saveRecent: saveRecent,
    loadRecent: loadRecent,
    loadWeights: loadWeights,
    chooseWeights: chooseWeights,
    terrainClass: terrainClass,
    distSea: distSea
  };
})();
