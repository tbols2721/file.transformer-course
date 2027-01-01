> [from docs] Alex Thornton, UCI. Original URL: https://ics.uci.edu/~thornton/ics32/ProjectGuide/Project0/InstallMac.html
> private study copy — no licence stated by the source; do not redistribute

ICS 32 Winter 2022 | [News](055_thornton_ics32_index_html.md) | [Course Reference](001_thornton_ics32_coursereference_html.md) | [Schedule](054_thornton_ics32_schedule_html.md) | [Project Guide](053_thornton_ics32_projectguide_html.md) | [Notes and Examples](042_thornton_ics32_notes_html.md) | [Reinforcement Exercises](011_thornton_ics32_exercises_html.md) | [Grade Calculator](012_thornton_ics32_gradecalculator_html.md) | [About Alex](../../mirror/~thornton/index.html)

 

---

 

ICS 32 Winter 2022  
 Project #0: *Square One*  
 Installation and Configuration on macOS

 

---

 

## Introduction

 

This document explains how to install the ICS 32 development environment on a machine running macOS. You'll need to be sure you pay attention to small details as you follow through them; as with many technical tasks, misspelling words, leaving out punctuation, or other seemingly minor mistakes can have fairly major consequences.

 

---

 

## Step 1: Download and installing Python

 

If you've taken previous coursework in Python, you may already have a version of Python installed on your machine, but it will be important that you use the right version in this course. What you need is **Python 3.10.1 macOS 64-bit Installer**, which is available at the following link.

 

- [Python 3.10.1 macOS 64-bit Universal Installer](https://www.python.org/ftp/python/3.10.1/python-3.10.1-macos11.pkg)

 

macOS ships with an older version of Python already installed, though that version is not sufficient for our work in the course, so you'll need to install Python 3.10.1. Different versions of Python can safely coexist on a system, and the version that ships with macOS should be left as-is (since built-in parts of the operating system depend on it).

 

The file linked above is a standard macOS installer (.pkg), so you should be able to simply download and install it as you would other macOS software. Follow the instructions on the installation screens — it's typically best to just accept the default settings.

 

By accepting the defaults, Python 3.10.1 will be installed in this location on your hard drive:

 

> ```
> 
> /Library/Frameworks/Python.framework/Versions/3.10
> ```

 

After the installation is complete, verify that this directory exists, then make a note of that location; we'll call that location your *Python root* from now on.

 

### Testing your Python installation

 

Some of you may never have used a Terminal window in macOS before, but we'll occasionally have use for it in this course. There are a variety of ways to do it on macOS and any of them will do; a quick Google search should reveal at least one way to do it. Once you've brought up a Terminal window, type the command **python3.10** at the prompt and hit the **Return** key. You should see something more or less like this show up in the Terminal window as a result:

 

> ```
> 
> Python 3.10.1 (tags/v3.10.1:2cd268a, Dec  6 2021, 19:10:37)
> [Clang 12.0.5 (clang-1205.0.22.11)] on darwin
> Type "help", "copyright", "credits" or "license" for more information.
> >>>
> ```

 

If so, type **quit()** and press Enter to stop the interpreter, then close the Command Prompt window; you're good to go and are ready to launch IDLE!

 

If you see a different version, that means you have another version of Python installed instead of the one linked above. (Don't worry too much about the date or the funny-looking "2cd268a" numbering; as long as you see "3.10.1", you're where you need to be.) If, instead, you see an error message similar to this one:

 

> ```
> 
> python3.10: Command not found.
> ```

 

then your installation was not successful. Seek assistance from your classmates who have successfully installed Python 3.10.1.

 

### Starting IDLE

 

Lastly, you'll want to be sure that you try starting IDLE and verify that it, too, is running the right version of Python. The easiest way to launch IDLE is to open **Applications**, then choose **Python 3.10**, then choose **IDLE.app**. You might also like to dock IDLE on the desktop menu bar, since you'll be using it often.

 

Once you start IDLE, you should see a window pop up, in which will appear the same message you saw when you started Python from the Terminal:

 

> ```
> 
> Python 3.10.1 (tags/v3.10.1:2cd268a, Dec  6 2021, 19:10:37)
> [Clang 12.0.5 (clang-1205.0.22.11)] on darwin
> Type "help", "copyright", "credits" or "license" for more information.
> >>>
> ```

 

If so, you're ready to roll!

 

---

 

## Congratulations!

 

Nice work! You should now be ready to proceed with your work this quarter. Additional installation guidance will be given as we need additional tools, but this will be sufficient to get started.
