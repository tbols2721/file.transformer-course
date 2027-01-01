> [from docs] Alex Thornton, UCI. Original URL: https://ics.uci.edu/~thornton/ics33/Notes/PythonSetup/macOS.html
> private study copy — no licence stated by the source; do not redistribute

ICS 33 Fall 2026 | [News](034_thornton_ics33_index_html.md) | [Course Reference](001_thornton_ics33_coursereference_html.md) | [Schedule](033_thornton_ics33_schedule_html.md) | [Project Guide](032_thornton_ics33_projectguide_html.md) | [Notes and Examples](028_thornton_ics33_notes_html.md) | [Reinforcement Exercises](004_thornton_ics33_exercises_html.md) | [Grade Calculator](005_thornton_ics33_gradecalculator_html.md) | [About Alex](../../mirror/~thornton/index.html)

 

---

 

ICS 33 Fall 2026  
 Notes and Examples: Python Setup for ICS 33 (macOS)

 

---

 

## Making sure these are the right instructions for you

 

These instructions are for those of you who are running macOS as your operating system. If you're running Windows instead, you'll want to switch to the [macOS](023_thornton_ics33_notes_pythonsetup_windows_html.md) version of these instructions.

 

If you're running Linux, you'll be on your own to get Python 3.14, Git, and Visual Studio Code installed, but, once you've done that, go to step 5 and finish the rest of these instructions, as there are some course-specific things you'll need to set up.

 

---

 

## The ICS 33 development environment

 

This course is built around the assumption that everyone — students and course staff alike — will be using the same *development environment*, which is to say that we'll all be using the same versions of the same tools to do our work. That way, everyone is on an equal footing, meaning that when there's a problem, we can rule out causes like "My version of Python doesn't have that function in its standard library" or "My preferred editor is not compatible with your preferred version control system," so we can keep our minds focused on the course material, rather than fighting uphill battles against our tools.

 

I should point out that this is a normal part of working in a team environment. In a professional setting, it's quite often the case that you won't be able to use only the tools that you prefer, because it's often more important for members of the team to be able to collaborate effectively and quickly than it is to scratch everyone's bespoke tool itches. So, getting used to the idea of rowing in the same direction as everyone else, especially when you're new to a team, is an important step toward being a good teammate.

 

So, your first order of business is setting up the tools you'll need for your work this quarter. There are three things you'll need to be sure you've installed.

 

- Python 3.14
 
- Git
 
- Visual Studio Code

 

It's worth following the installation instructions here, rather than just doing your own thing, so that everyone is on the same page.

 

---

 

## Step 1: Show file name extensions

 

The first step is not to install a software package at all, but to be sure you've configured a macOS setting so that it's not set in a way that's fine for everyday users, but very troublesome for those of us who write programs or do other serious work. When macOS displays its filenames, it can sometimes hide the "file name extension" (i.e., the part of the filename that follows the last dot), so that a file named **alex.txt** will simply have its name displayed as **alex** instead, with an icon used to visually differentiate one "type" of file from another.

 

This default is fine for casual users, but is certain to cause us problems in this course — and routinely causes problems for students in courses where there is programming involved — so everyone needs to turn this off, which is easy to do.

 

- Launch the **Finder** application.
 
- Under the **Finder** menu, select **Preferences**.
 
- This pops up a dialog titled **Finder Preferences**. Click **Advanced** to reveal the "advanced" settings.
 
- Make sure that **Show all filename extensions** is checked (i.e., we want this).
 
- Dismiss the **Finder Preferences** window.

 

Seriously! Do this! You'll be very glad you did; as a programmer, filenames and their extensions are often relevant to the work you're doing, so it's important to see filenames as they are.

 

---

 

## Step 2: Downloading and installing Python

 

If you've taken previous coursework in Python, you may already have a version of Python installed on your machine, but it will be important that you use the right version in this course: 3.14. As of this writing, the latest release of Python 3.14 is **Python 3.14.7 macOS installer**, which is available at the following link.

 

- [Python 3.14.7 macOS installer](https://www.python.org/ftp/python/3.14.7/python-3.14.7-macos11.pkg)

 

Before you run this, it's not a bad idea to uninstall any other version you already have installed. While different versions of Python can safely coexist on a system in some cases, they do cause some confusion, so if you don't have a specific reason to maintain multiple versions, it's easiest to keep just one. You can uninstall Python just as you would any other macOS application.

 

When you run this, the installer's defaults are all reasonable, so there's nothing that needs to be configured. Proceed through the installer's screens, accepting licenses and other default settings.

 

At the conclusion of the installation, it's a good idea to follow the advice on the last screen: Opening the **Finder** window, navigating to **Applications** and then **Python 3.14**, and double-clicking on the **Install Certificates** icon (which will be named **Install Certificates.command** if you're no longer hiding file name extensions) to install a set of *root certificates* that will allow Python 3.14 to use HTTPS to communicate with web sites and web services.

 

When you're done, you can feel free to delete the Python installer you downloaded; you won't need it again.

 

### Verifying that you've installed Python correctly

 

It's possible that you'll have never used a Terminal window in macOS before, but we'll have a need for a few command-line skills in this course. There are a variety of ways to launch a Terminal window on macOS and any of them will do; a quick Google search should reveal at least one way to do it. Once you've started a Terminal window, type the command `python3` at the prompt and press the Return key. You should see something more or less like this show up in the Terminal window afterward.

 

```

Python 3.14.7 (v3.14.7:823f0323ee6, Aug  5 2026, 07:07:01) [Clang 21.0.0 (clang-2100.1.1.101)] on darwin
Type "help", "copyright", "credits" or "license" for more information.
>>>
```

 

If so, type `quit()` and press Enter to stop the Python shell, then close the Command Prompt window; you're good to go and are ready to continue these instructions.

 

If you see a version that doesn't begin with `3.14`, that means you have another version of Python installed and it's configured as the default. If, intead, you see an error message similar to this one:

 

```

zsh: command not found: python3
```

 

then your installation was not successful. Seek assistance from your classmates who have successfully installed Python 3.14.

 

### Choosing the right version of Python

 

The version of Python is important to get right. We all need to be on version 3.14 for this course, though it's not important which minor release (e.g., 3.14.7 or 3.14.0) you install. Using any version other than 3.14 exposes you to risks that will interfere with your work and your ability to obtain a high score when we grade it — and note that you bear all of this risk.

 

- If you use Python 3.13 or older, there's a genuine risk that some of the code we provide won't run properly, as we'll feel free to teach and use features added in Python 3.14, and won't generally take the time to point out which features those are or how those same goals could be achieved using features from previous versions of Python.
 
- If you use pre-releases of Python 3.15 — or a final version of it, upon its scheduled release in October 2026 — there's a genuine risk that you'll submit code that we won't be able to run when we grade it, because you unknowingly relied on a feature that was added in Python 3.15. We'll be grading using Python 3.14 and will not be willing to work around these issues after submission.

 

---

 

## Step 3: Downloading and installing Git

 

The next thing you'll need to install is a version control system called Git, which we'll be using throughout the quarter. Fortunately, macOS provides a straightforward way to install Git — along with a number of other common tools related to software development — via a package known as Xcode Command Line Tools. Installing XCode Command Line Tools will install Git, if you don't have it already.

 

Installation is straightforward. Open the Terminal application, then, at the ensuing prompt, type the command `xcode-select --install`. (The spacing, capitalization, and dashes are all important there.) Once that command has completed successfully, Git (and the other Xcode Command Line Tools) will have been downloaded and installed.

 

---

 

## Step 4: Downloading and installing Visual Studio Code

 

Finally, you'll need to install Visual Studio Code, the integrated development environment that we'll be using for our work this quarter.

 

- [Download Visual Studio Code](https://code.visualstudio.com/Download)

 

Underneath where it displays various downloads for macOS, you'll likely want the **.dmg** for Apple Silicon. Get that, unless you're sure you want or need something else.

 

Run the installer that you downloaded, as you normally would. There will be a few questions, for which the defaults will be fine, unless you're sure you want or need something else.

 

When the installer is finished, it will ask you if you want to launch Visual Studio Code. Go ahead and launch it, because that'll prepare you for the next step.

 

---

 

## Step 5: Installing the Visual Studio Code Python extension

 

Visual Studio Code is a development environment that supports a variety of programming languages, libraries, tools, and so on. Because of the breadth of its abilities, it doesn't include everything in its base installation. Instead, once you've installed it, you can then install *extensions* into it, which allow you to customize it for your needs.

 

For our needs, we'll only need one extension: **Python** (from Microsoft). That includes a handful of things that we'll be needing, and will constitute everything we'll require for our Python development this quarter.

 

Installing extensions is simple, once you know where to look. Once Visual Studio Code starts up, you should see a column of icons along the left-hand side of the window. Hovering over each reveals a title, which will be things like **Explorer** and **Search**. You'll want to find the one titled **Extensions** and click that, which will reveal the Extensions view.

 

At the top of that view, where it says **Search Extensions in Marketplace**, type `python`. After a short search, you should see a long list of possible extensions — many more than we'll need for our purposes. Of those, one should have the name **Python** (no more, no less) with the publisher listed underneath as **Microsoft**. Click the **Install** button associated with that extension.

 

Once it's installed, you may need to restart Visual Studio Code, but you're otherwise good to go.

 

---

 

## Step 6: Creating an ICS 33 playground

 

There's one more thing we'll need in order to do our work this quarter. Each time we work on a new project or a new assignment, we'll need a *folder* or *directory*, which is the basic unit of organizing work in Visual Studio Code.

 

Because we'll be doing a lot of experimentation throughout the quarter, it's a good idea for us to all have a place to organize those experiments, so let's start by creating a *playground* environment. The name might seem silly, but, even as a middle-aged guy, I use environments I call "playgrounds" every day, when I need to quickly verify the behavior of some library function, experiment with a small-picture design idea, or otherwise do something that supports my real work, but would be disruptive to attempt in my broader project until I have a clearer picture of where I'm trying to go. In lecture, I'll be using a playground, as well, so it's not a bad idea for us to all share one. (That's not to say that we'll all have access to the same files, but we'll at least have things organized the same way, configured identically, and so on. If you see me doing something in lecture, you'll be able to do the same thing the same way.)

 

Setting up a playground is as simple as clicking the link below. You must already have installed both Git and Visual Studio Code before you click it!

 

- [ICS 33 Playground](vscode://vscode.git/clone?url=https://ics.uci.edu/~thornton/ics33/Repos/ICS33.Playground.git)

 

Your browser should respond by asking if you want to launch Visual Studio Code. Once you do that, it'll ask you where you want that playground folder to be saved, then open it in Visual Studio Code for you.

 

You're not quite out of the woods yet. Now that the playground is open in Visual Studio Code, you'll need to allow it to finish its setup. (Don't worry; you'll only need to do this once for your playground, but be aware that you'll need to do this on every subsequent assignment, so it's wise to learn how to do it now.)

 

### Designating your playground folder as "trusted"

 

For security reasons, a newly opened folder in Visual Studio Code is not considered "trusted," which means that there are significant limitations on what you're allowed to do with it. We'll need to lift those restrictions, though. At the top of the Visual Studio Code window, you'll likely see a message saying that "Restricted Mode is intended for safe code browsing. Trust this folder to enable all features." Click the Manage link, which will pop up a dialog offering you the ability to trust it. Click the **Trust** button, close the dialog, and your playground is now trusted.

 

It's been my recent experience that Visual Studio Code won't always pick up the settings specified in an already-opened folder when it's initially designated as trusted. At this point in the process, I'll generally close the folder and then re-open it, just to be sure all of the Visual Studio Code settings are picked up properly.

 

### Running the setup script

 

Finally, you'll need to run a script that completes a few setup tasks, to finally make your playground ready for use.

 

From the **Terminal** menu, select **New Terminal**, which will summon a terminal window. You'll see a *prompt*, which displays (among other things) the location of your playground folder.

 

At that prompt, type `./setup.sh` (the dots and the slash are both important here) and hit the Return key. You'll see some output describing a few final setup tasks being undertaken by that script. When it finishes, you'll see another prompt, at which point you'll know it's done. Type `exit` and hit the Return key, which will close that terminal window.

 

That's it. You're ready to go!

 

---

 

## A brief tour of the playground

 

Now that you've got a complete playground folder, let's take a look at what's in it. If you don't see the Explorer view along the left-hand side, click the **Explorer** button (it looks like a slightly folded piece of paper) at the top-left.

 

- A directory named `src` — short for "source code," a common name used for a directory that contains the code that makes up the program or library being built — which is where you'll write any Python modules you'd like. (When you work on projects, this is where you'll write the program we're asking you to write.)
 
- A directory named `tests`, which is where you'll write any Python unit tests you'd like, to keep them separate from the source code. 

- Within that directory, there will be a file named `__init__.py`, whose purpose is to make it possible to import any of the `src` modules from any of the test modules in the `tests` directory. For example, if you have a module named `person.py` in `src`, you'll be able to write **import person** in any test module and it'll work fine.
 
- A directory named `.setup`, which contains some things that ran during the setup process, but that will not be needed again. (Still, it's best to keep them on hand, in case you need to run the setup process again.)
 
- A directory named `.venv`, which contains a *virtual environment*, which is a completely separate, self-contained Python installation that you place into a chosen directory. Once activated, you'll be working within that environment instead of your "global" Python installation, which means you can work with relative impunity, installing packages without fear that they'll conflict with packages used in other virtual environments. (That way, if you're working on many projects simultaneously, and those projects have different needs, those needs are isolated from each other.) Now that this virtual environment is in place, Visual Studio Code will activate it automatically the next time we launch a terminal.
 
- A directory named `.vscode`, which contains some settings that we'll all use in Visual Studio Code, so that we're all able to see (more or less) the same things and make the same decisions.
 
- The `setup.sh` file you ran to initiate the setup process, along with a `setup.bat` file that does something similar for students running Windows instead.
 
- A few other files that configure Git and code coverage measurement, which we'll describe in more detail in [Project 0](029_thornton_ics33_projectguide_project0_html.md).

 

---

 

## Writing some Python code and interacting with it

 

In the Explorer view, right-click the `src` directory and select **New File...**. You'll see a new entry appear underneath `src`, waiting for you to give it a name. Type the name `person.py`, then hit the Return key. A new file `person.py` will open and you'll now be able to edit it. Write this code and save it into that file.

 

```

class Person:
    def __init__(self, name: str):
        self._name = name

    def name(self) -> str:
        return self._name
```

 

### Trying it out

 

From the **Terminal** menu, select **New Terminal**. A new terminal window will appear, with the virtual environment already activated. To run a Python interactive shell with your new module loaded into it, type `python3 -i -m person` and hit the Return key. (If, instead, you want to execute a module and *not* follow it up with an interactive shell, you'd use `python3 -m person` instead.)

 

You'll now see a standard-looking `>>>` Python shell prompt, with which you can interact with the code you just wrote.

 

```

>>> boo = Person('boo')
>>> chancy = Person('Chancy')
>>> churro = Person('Churro')     # All three of my boys!  They're not people, per se, but let's let that go!
>>> boo.name(), chancy.name(), churro.name()
    ('Boo', 'Chancy', 'Churro')
```

 

Typing `quit()` at the prompt closes the Python shell and takes you back to a terminal prompt.
