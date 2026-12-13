class Log():
    def __init__(self, logfile, SILENT = False, PREFIX = "", SUFFIX = "\n"):
        self.logfile = logfile
        self.SILENT = SILENT
        self.PREFIX = PREFIX
        self.SUFFIX = SUFFIX
        self.NEW_LOG_FILE_CREATED = False

    def log(self, message):
        if not self.NEW_LOG_FILE_CREATED:
            with open(self.logfile, 'w') as fh:
                fh.write(f"{self.PREFIX}{message}{self.SUFFIX}")
            self.NEW_LOG_FILE_CREATED = True
        else:
            with open(self.logfile, 'a') as fh:
                fh.write(f"{self.PREFIX}{message}{self.SUFFIX}")

        if not self.SILENT:
            print(message)