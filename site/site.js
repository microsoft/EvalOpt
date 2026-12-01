// Progressive enhancement only: every page is complete without this file.
(function () {
  "use strict";

  // Navigation hairline once the page has scrolled.
  var nav = document.getElementById("nav");
  if (nav) {
    var onScroll = function () { nav.classList.toggle("scrolled", window.scrollY > 8); };
    onScroll();
    window.addEventListener("scroll", onScroll, { passive: true });
  }

  // Gentle section reveal. Skipped when reduced motion is requested or the
  // browser lacks IntersectionObserver; content is then shown immediately.
  var reveal = Array.prototype.slice.call(document.querySelectorAll(".reveal"));
  var reduce = window.matchMedia && window.matchMedia("(prefers-reduced-motion: reduce)").matches;
  if (reduce || !("IntersectionObserver" in window)) {
    reveal.forEach(function (el) { el.classList.add("is-visible"); });
  } else {
    var io = new IntersectionObserver(function (entries) {
      entries.forEach(function (entry) {
        if (entry.isIntersecting) {
          entry.target.classList.add("is-visible");
          io.unobserve(entry.target);
        }
      });
    }, { rootMargin: "0px 0px -8% 0px", threshold: 0.05 });
    reveal.forEach(function (el) {
      // Sections already in view on load (e.g. after following an anchor) appear at once.
      if (el.getBoundingClientRect().top < window.innerHeight) { el.classList.add("is-visible"); }
      else { io.observe(el); }
    });
  }

  // Video: show a readable fallback if the media file cannot be loaded.
  var video = document.querySelector("[data-video]");
  var err = document.querySelector("[data-video-error]");
  if (video && err) {
    var show = function () { err.hidden = false; };
    var source = video.querySelector("source");
    if (source) { source.addEventListener("error", show); }
    video.addEventListener("error", show);
    // A fast local 404 can arrive before this deferred script attaches its
    // listeners. Reflect an already-failed media state as well.
    if (video.error || video.networkState === HTMLMediaElement.NETWORK_NO_SOURCE) { show(); }
  }

  var trace = document.querySelector("[data-trace]");
  if (trace) {
    var steps = Array.from(trace.querySelectorAll("li"));
    var button = trace.querySelector("button");
    var status = trace.querySelector("[role=status]");
    var current = -1;
    button.hidden = false;
    button.addEventListener("click", function () {
      current = (current + 1) % steps.length;
      steps.forEach(function (item, index) {
        item.classList.toggle("is-current", current === index);
      });
      status.textContent = steps[current].querySelector("h3").textContent;
      var buttonLabel = button.querySelector("span");
      if (buttonLabel) { buttonLabel.textContent = steps[current].dataset.next; }
      else { button.textContent = steps[current].dataset.next; }
    });
  }
})();
