"use strict";

(function () {
  var root = document.querySelector("main");
  if (!root) {
    return;
  }
  root.setAttribute("data-ready", "true");

  var form = document.querySelector("form");
  if (form) {
    form.addEventListener("submit", function (event) {
      event.preventDefault();
      sendSignIn();
    });
  }

  var signOut = document.getElementById("signout");
  if (signOut) {
    signOut.addEventListener("click", function () {
      sendSignOut();
    });
  }

  function fieldValue(id) {
    var element = document.getElementById(id);
    if (!element) {
      return "";
    }
    return element.value;
  }

  function pageToken() {
    var page = document.querySelector("main");
    return page ? page.getAttribute("data-csrf") || "" : "";
  }

  function setPageToken(token) {
    var page = document.querySelector("main");
    if (page) {
      page.setAttribute("data-csrf", token);
    }
  }

  // A login token is single-use. After a refused sign-in or a sign-out, read a
  // fresh one from the sign-in page. DOMParser does not run scripts.
  function refreshLoginToken() {
    fetch("/login", { credentials: "same-origin" }).then(function (response) {
      return response.text();
    }).then(function (html) {
      var parsed = new DOMParser().parseFromString(html, "text/html");
      var fresh = parsed.querySelector("main");
      setPageToken(fresh ? fresh.getAttribute("data-csrf") || "" : "");
    }).catch(function () {
      setPageToken("");
    });
  }

  function sendSignIn() {
    var payload = {
      username: fieldValue("username"),
      password: fieldValue("password")
    };
    fetch("/login", {
      method: "POST",
      headers: {
        "Content-Type": "application/json",
        "X-CSRF-Token": pageToken()
      },
      credentials: "same-origin",
      body: JSON.stringify(payload)
    }).then(function (response) {
      return response.json().then(function (body) {
        var status = document.getElementById("status");
        if (response.ok && body.csrf_token) {
          if (status) {
            status.textContent = "signed in";
          }
          setPageToken(body.csrf_token);
          return;
        }
        if (status) {
          status.textContent = "sign-in refused";
        }
        refreshLoginToken();
      });
    }).catch(function () {
      var status = document.getElementById("status");
      if (status) {
        status.textContent = "sign-in refused";
      }
      refreshLoginToken();
    });
  }

  function sendSignOut() {
    fetch("/logout", {
      method: "POST",
      credentials: "same-origin",
      headers: { "X-CSRF-Token": pageToken() }
    }).then(function (response) {
      if (response.ok) {
        refreshLoginToken();
      }
      var status = document.getElementById("status");
      if (!status) {
        return;
      }
      status.textContent = response.ok ? "signed out" : "sign-out refused";
    });
  }
})();
