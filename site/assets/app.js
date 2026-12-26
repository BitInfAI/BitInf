(() => {
  'use strict';

  const nav = document.getElementById('nav');
  const burger = document.getElementById('nav-burger');
  if (burger) {
    burger.addEventListener('click', () => {
      const open = nav.classList.toggle('open');
      burger.setAttribute('aria-expanded', String(open));
    });
    document.querySelectorAll('#nav-links a').forEach((link) => {
      link.addEventListener('click', () => {
        nav.classList.remove('open');
        burger.setAttribute('aria-expanded', 'false');
      });
    });
  }
  const onScroll = () => nav.classList.toggle('scrolled', window.scrollY > 8);
  onScroll();
  window.addEventListener('scroll', onScroll, { passive: true });

  const track = document.getElementById('track');
  const slides = track ? Array.from(track.querySelectorAll('.slide')) : [];
  const dots = document.getElementById('deck-dots');
  const prev = document.getElementById('deck-prev');
  const next = document.getElementById('deck-next');
  const urlPath = document.getElementById('url-path');
  const paths = ['/v1/chat/completions', '/v1/messages', '/tui', '/api/state'];
  let current = 0;
  let timer = null;

  const show = (index) => {
    if (!slides.length) return;
    current = (index + slides.length) % slides.length;
    track.style.transform = `translateX(-${current * 100}%)`;
    if (dots) {
      dots.querySelectorAll('.deck-dot').forEach((dot, i) => {
        dot.classList.toggle('active', i === current);
        dot.setAttribute('aria-selected', String(i === current));
      });
    }
    if (urlPath) urlPath.textContent = paths[current % paths.length];
  };

  if (slides.length) {
    slides.forEach((slide, i) => {
      slide.setAttribute('aria-hidden', String(i !== 0));
    });
    if (dots) {
      slides.forEach((_, i) => {
        const dot = document.createElement('button');
        dot.type = 'button';
        dot.className = 'deck-dot' + (i === 0 ? ' active' : '');
        dot.setAttribute('role', 'tab');
        dot.setAttribute('aria-label', `第 ${i + 1} 张`);
        dot.setAttribute('aria-selected', String(i === 0));
        dot.addEventListener('click', () => { show(i); restart(); });
        dots.appendChild(dot);
      });
    }
    const mark = () => slides.forEach((slide, i) => slide.setAttribute('aria-hidden', String(i !== current)));
    const go = (delta) => { show(current + delta); mark(); };
    if (prev) prev.addEventListener('click', () => { go(-1); restart(); });
    if (next) next.addEventListener('click', () => { go(1); restart(); });
    const deck = document.getElementById('deck');
    if (deck) {
      deck.addEventListener('mouseenter', stop);
      deck.addEventListener('mouseleave', start);
      deck.addEventListener('focusin', stop);
      deck.addEventListener('focusout', start);
      deck.addEventListener('keydown', (event) => {
        if (event.key === 'ArrowRight') { go(1); restart(); }
        if (event.key === 'ArrowLeft') { go(-1); restart(); }
      });
    }
    const reduced = window.matchMedia && window.matchMedia('(prefers-reduced-motion: reduce)').matches;
    function start() { if (!reduced && !timer) timer = window.setInterval(() => go(1), 5200); }
    function stop() { if (timer) { window.clearInterval(timer); timer = null; } }
    function restart() { stop(); start(); }
    show(0);
    start();
    document.addEventListener('visibilitychange', () => {
      if (document.hidden) stop(); else start();
    });
  }

  const reveals = document.querySelectorAll('.reveal');
  if ('IntersectionObserver' in window) {
    const observer = new IntersectionObserver((entries) => {
      entries.forEach((entry) => {
        if (entry.isIntersecting) {
          entry.target.classList.add('in');
          observer.unobserve(entry.target);
        }
      });
    }, { threshold: 0.08, rootMargin: '0px 0px -36px 0px' });
    reveals.forEach((el) => observer.observe(el));
  } else {
    reveals.forEach((el) => el.classList.add('in'));
  }

  document.querySelectorAll('.copy-btn').forEach((button) => {
    button.addEventListener('click', async () => {
      const text = button.getAttribute('data-copy') || '';
      try {
        await navigator.clipboard.writeText(text);
      } catch {
        const area = document.createElement('textarea');
        area.value = text;
        area.style.position = 'fixed';
        area.style.opacity = '0';
        document.body.appendChild(area);
        area.select();
        document.execCommand('copy');
        area.remove();
      }
      const original = button.textContent;
      button.textContent = '已复制';
      window.setTimeout(() => { button.textContent = original; }, 1400);
    });
  });
})();
